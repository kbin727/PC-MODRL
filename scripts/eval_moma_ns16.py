"""Evaluate MOMA-DRL v2 (best_model.pth) across ALL 81 eos_scale81 instances with
N_s = 16 parallel starts (1 greedy + 15 sampled, temp=1.0, seed=42) -- 100% pure
end-to-end neural policy matching Table III & Algorithm 1 (ZERO local search!).
Uses adaptive chunking so VRAM stays clean (zero WDDM paging) and checkpoints per instance!
"""
import os, pickle, sys, time
import numpy as np
import pandas as pd
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from moma_aeos.metrics import hypervolume_2d, nondominated
from moma_aeos.weca_ar import NumbaBatchInsertEnv, PackedInstance, WECAPolicy

WECA = os.path.join(ROOT, "results", "weca_results")
CACHE = os.path.join(ROOT, "results", "eos_scale81")
CKPT_V2 = os.path.join(WECA, "models", "weca_atc_v2", "best_model.pth")
CKPT_DIR = os.path.join(WECA, "scale81_v2_ns16_ckpt")
OUT_PKL = os.path.join(WECA, "scale81_v2_ns16_fronts.pkl")
OUT_CSV = os.path.join(WECA, "scale81_v2_ns16_compare.csv")
os.makedirs(CKPT_DIR, exist_ok=True)

NS = 16
K = 100
TEMP = 1.0
SEED = 42

device = torch.device("cuda")
model = WECAPolicy(
    input_dim=10, d_model=96, n_heads=6, n_layers=3, clip_c=10.0,
    use_cond=True, use_attn=True, use_dyn_ctx=True,
).to(device)
model.load_state_dict(torch.load(CKPT_V2, map_location=device)["model"])
model.eval()

d3 = pd.read_csv(os.path.join(WECA, "scale81_v2_vs_300g.csv")).set_index("instance")
names = sorted(d3.index.tolist(), key=lambda s: (int(s.split("-")[0][1:]), int(s.split("-")[1][1:])))
ws = np.linspace(0.0, 1.0, K)


def eval_ns16(pk: PackedInstance, cap: int, seed: int = SEED, record_anytime: bool = False):
    torch.manual_seed(seed)
    np.random.seed(seed)
    # Keep M * B <= 1.0e6 to stay safely inside GPU L2/VRAM without paging
    max_b = max(NS, min(K * NS, int(1.0e6 // max(1, pk.M))))
    chunk_k = max(1, min(K, max_b // NS))
    # Prefer balanced chunk sizes
    if chunk_k > 50 and K == 100:
        chunk_k = 50
    elif 34 <= chunk_k <= 49:
        chunk_k = 34
    elif 25 <= chunk_k <= 33:
        chunk_k = 25
    elif 20 <= chunk_k <= 24:
        chunk_k = 20
    elif 10 <= chunk_k <= 19:
        chunk_k = 10

    all_pts = []
    anytime = []
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        # Run start 0 (greedy across ALL K=100) FIRST for instant anytime curve!
        if record_anytime:
            pt_all = torch.tensor([[w, 1.0 - w] for w in ws], dtype=torch.float32, device=device)
            hl, hg, hn, kn = model.encode(pk.feats_t.unsqueeze(0).expand(K, -1, -1), pt_all)
            h_last = model.start_tok.expand(K, -1).clone()
            q_exp = pk.quals_t.unsqueeze(0).expand(K, -1)
            env = NumbaBatchInsertEnv(pk, K, max_steps=cap)
            env.reset(ws.astype(np.float64))
            act_buf = np.full(K, -1, dtype=np.int32)
            best_atc = np.full(K, -1e18); best_f1 = np.zeros(K); best_f2 = np.zeros(K)
            for _ in range(cap):
                if not env.active.any(): break
                ab = env.active.copy()
                logits = model.step_logits(
                    hl, hg, h_last, kn,
                    torch.from_numpy(env.ctx).to(device),
                    torch.from_numpy(env.feas).to(device),
                    q_exp,
                    torch.from_numpy(env.st_norm).to(device),
                    torch.from_numpy(env.sl_norm).to(device),
                )
                at = torch.argmax(logits, dim=-1)
                act_buf[:] = np.where(ab, at.cpu().numpy().astype(np.int32), -1)
                h_new = hn.gather(1, at.view(K, 1, 1).expand(K, 1, model.D)).squeeze(1)
                h_last = torch.where(torch.from_numpy(ab).to(device).unsqueeze(1), h_new, h_last)
                env.step(act_buf, is_atc=True, rho=0.05)
                f1 = env.ctx[:, 0].astype(np.float64); f2 = env.ctx[:, 1].astype(np.float64)
                d1 = ws * (1.0 - f1); d2 = (1.0 - ws) * (1.0 - f2)
                atc = -np.maximum(d1, d2) - 0.05 * (d1 + d2)
                imp = ab & (atc > best_atc)
                best_atc = np.where(imp, atc, best_atc)
                best_f1 = np.where(imp, f1, best_f1)
                best_f2 = np.where(imp, f2, best_f2)
            all_pts.extend(zip(best_f1.tolist(), best_f2.tolist()))
            torch.cuda.synchronize()
            nd0 = nondominated(all_pts)
            anytime.append((1, time.perf_counter() - t0, float(hypervolume_2d(nd0))))
            # Remaining 15 sampled starts
            for s_idx in range(2, NS + 1):
                h_last = model.start_tok.expand(K, -1).clone()
                env.reset(ws.astype(np.float64))
                best_atc[:] = -1e18; best_f1[:] = 0.0; best_f2[:] = 0.0
                for _ in range(cap):
                    if not env.active.any(): break
                    ab = env.active.copy()
                    logits = model.step_logits(
                        hl, hg, h_last, kn,
                        torch.from_numpy(env.ctx).to(device),
                        torch.from_numpy(env.feas).to(device),
                        q_exp,
                        torch.from_numpy(env.st_norm).to(device),
                        torch.from_numpy(env.sl_norm).to(device),
                    )
                    probs = torch.softmax(logits / TEMP, dim=-1)
                    bad = torch.isnan(probs).any(dim=-1) | (probs.sum(dim=-1) <= 0)
                    if bad.any():
                        probs[bad] = 1.0 / probs.shape[-1]
                    at = torch.multinomial(probs, 1).squeeze(-1)
                    act_buf[:] = np.where(ab, at.cpu().numpy().astype(np.int32), -1)
                    h_new = hn.gather(1, at.view(K, 1, 1).expand(K, 1, model.D)).squeeze(1)
                    h_last = torch.where(torch.from_numpy(ab).to(device).unsqueeze(1), h_new, h_last)
                    env.step(act_buf, is_atc=True, rho=0.05)
                    f1 = env.ctx[:, 0].astype(np.float64); f2 = env.ctx[:, 1].astype(np.float64)
                    d1 = ws * (1.0 - f1); d2 = (1.0 - ws) * (1.0 - f2)
                    atc = -np.maximum(d1, d2) - 0.05 * (d1 + d2)
                    imp = ab & (atc > best_atc)
                    best_atc = np.where(imp, atc, best_atc)
                    best_f1 = np.where(imp, f1, best_f1)
                    best_f2 = np.where(imp, f2, best_f2)
                all_pts.extend(zip(best_f1.tolist(), best_f2.tolist()))
                torch.cuda.synchronize()
                nd_s = nondominated(all_pts)
                all_pts = nd_s.tolist()
                anytime.append((s_idx, time.perf_counter() - t0, float(hypervolume_2d(nd_s))))
        else:
            for k0 in range(0, K, chunk_k):
                k1 = min(K, k0 + chunk_k)
                kc = k1 - k0
                B = kc * NS
                wc = np.repeat(ws[k0:k1], NS).astype(np.float64)
                pt_u = torch.tensor([[w, 1.0 - w] for w in ws[k0:k1]], dtype=torch.float32, device=device)
                hl_u, hg_u, hn_u, kn_u = model.encode(pk.feats_t.unsqueeze(0).expand(kc, -1, -1), pt_u)
                hl = hl_u.repeat_interleave(NS, dim=0)
                hg = hg_u.repeat_interleave(NS, dim=0)
                hn = hn_u.repeat_interleave(NS, dim=0)
                kn = kn_u.repeat_interleave(NS, dim=0)
                q_exp = pk.quals_t.unsqueeze(0).expand(B, -1)
                h_last = model.start_tok.expand(B, -1).clone()
                env = NumbaBatchInsertEnv(pk, B, max_steps=cap)
                env.reset(wc)
                act_buf = np.full(B, -1, dtype=np.int32)
                best_atc = np.full(B, -1e18); best_f1 = np.zeros(B); best_f2 = np.zeros(B)
                is_greedy = torch.zeros(B, dtype=torch.bool, device=device)
                is_greedy[0::NS] = True
                for _ in range(cap):
                    if not env.active.any(): break
                    ab = env.active.copy()
                    logits = model.step_logits(
                        hl, hg, h_last, kn,
                        torch.from_numpy(env.ctx).to(device),
                        torch.from_numpy(env.feas).to(device),
                        q_exp,
                        torch.from_numpy(env.st_norm).to(device),
                        torch.from_numpy(env.sl_norm).to(device),
                    )
                    ag = torch.argmax(logits, dim=-1)
                    probs = torch.softmax(logits / TEMP, dim=-1)
                    bad = torch.isnan(probs).any(dim=-1) | (probs.sum(dim=-1) <= 0)
                    if bad.any():
                        probs[bad] = 1.0 / probs.shape[-1]
                    asamp = torch.multinomial(probs, 1).squeeze(-1)
                    at = torch.where(is_greedy, ag, asamp)
                    act_buf[:] = np.where(ab, at.cpu().numpy().astype(np.int32), -1)
                    h_new = hn.gather(1, at.view(B, 1, 1).expand(B, 1, model.D)).squeeze(1)
                    h_last = torch.where(torch.from_numpy(ab).to(device).unsqueeze(1), h_new, h_last)
                    env.step(act_buf, is_atc=True, rho=0.05)
                    f1 = env.ctx[:, 0].astype(np.float64); f2 = env.ctx[:, 1].astype(np.float64)
                    d1 = wc * (1.0 - f1); d2 = (1.0 - wc) * (1.0 - f2)
                    atc = -np.maximum(d1, d2) - 0.05 * (d1 + d2)
                    imp = ab & (atc > best_atc)
                    best_atc = np.where(imp, atc, best_atc)
                    best_f1 = np.where(imp, f1, best_f1)
                    best_f2 = np.where(imp, f2, best_f2)
                all_pts.extend(zip(best_f1.tolist(), best_f2.tolist()))
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    nd = np.asarray(nondominated(all_pts), dtype=np.float64)
    return float(hypervolume_2d(nd)), dt, nd, anytime


t_all = time.perf_counter()
fronts = {}
rows = []
for idx, nm in enumerate(names, 1):
    cp = os.path.join(CKPT_DIR, f"{nm}.pkl")
    if os.path.exists(cp):
        d = pickle.load(open(cp, "rb"))
        hv, dt, nd = d["hv"], d["time_s"], d["front"]
    else:
        inst = pickle.load(open(os.path.join(CACHE, f"{nm}.pkl"), "rb"))
        pk = PackedInstance(inst, device)
        cap = min(len(inst.targets), 1200)
        if idx == 1:
            eval_ns16(pk, 20)
        rec = (nm == "S20-T800")
        hv, dt, nd, anytime = eval_ns16(pk, cap, record_anytime=rec)
        if rec and anytime:
            at_rows = [{"start": 0, "time_s": 0.0, "hv": 0.0}] + [
                {"start": s, "time_s": t, "hv": h} for s, t, h in anytime
            ]
            pd.DataFrame(at_rows).to_csv(os.path.join(WECA, "s20_t800_scale81_drl_ns16_trace.csv"), index=False)
        del pk
        torch.cuda.empty_cache()
        tmp = cp + ".tmp"
        pickle.dump({"hv": hv, "time_s": dt, "n_nd": len(nd), "front": nd}, open(tmp, "wb"))
        os.replace(tmp, cp)

    r = d3.loc[nm]
    best4 = max(r.nsga2_hv, r.spea2_hv, r.smsemoa_hv, r.moead_hv)
    fronts[nm] = {"hv": hv, "time_s": dt, "n_nd": len(nd), "front": nd}
    rows.append({
        "instance": nm, "n_sats": int(r.n_sats), "tps": int(r.tps), "n_targets": int(r.n_targets),
        "ns16_hv": hv, "ns16_time_s": dt, "ns16_nd": len(nd),
        "ns1_hv": float(r.drl_hv), "monp_hv": float(r.monp_hv), "best4_300g": float(best4),
    })
    if idx <= 3 or idx % 9 == 0 or nm in ("S10-T400", "S20-T800", "S50-T3000"):
        print(
            f"  [{idx:2d}/81] {nm:9s} ns16={hv:.4f}({dt:4.1f}s) | ns1={r.drl_hv:.4f} | "
            f"vs300g={(hv-best4)/best4*100:+5.2f}% | elapsed={(time.perf_counter()-t_all)/60:.1f}m",
            flush=True,
        )

pickle.dump(fronts, open(OUT_PKL, "wb"))
df = pd.DataFrame(rows)
df.to_csv(OUT_CSV, index=False)
print(f"\nDONE ALL 81 N_s=16 in {(time.perf_counter()-t_all)/60:.1f} min!")
for grp, m in [("SMALL (27)", df.n_sats<=10), ("MEDIUM (27)", (df.n_sats>=15)&(df.n_sats<=25)), ("LARGE (27)", df.n_sats>=30), ("OVERALL (81)", df.n_sats>0)]:
    s = df[m]
    print(f"  {grp:12s}: ns16={s.ns16_hv.mean():.4f}({s.ns16_time_s.mean():4.1f}s) | vs300g: {(s.ns16_hv>s.best4_300g).sum()}/{len(s)} ({((s.ns16_hv-s.best4_300g)/s.best4_300g*100).mean():+.2f}%) | vsMONP: {(s.ns16_hv>s.monp_hv).sum()}/{len(s)} ({((s.ns16_hv-s.monp_hv)/s.monp_hv*100).mean():+.2f}%)")
