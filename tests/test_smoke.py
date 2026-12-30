import os
import sys
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from moma_aeos.metrics import hypervolume_2d, igd, nondominated
from moma_aeos.weca_ar import WECAPolicy


def test_hv_and_igd():
    pts = [(0.2, 0.8), (0.5, 0.5), (0.8, 0.2), (0.3, 0.3)]
    nd = nondominated(pts)
    assert len(nd) == 3
    hv = hypervolume_2d(nd, ref=(0.0, 0.0))
    assert abs(hv - 0.37) < 1e-12
    assert abs(igd(nd, nd)) < 1e-12


def test_checkpoint_loads():
    ckpt_path = os.path.join(ROOT, "models", "moma_drl_best.pth")
    assert os.path.exists(ckpt_path)
    model = WECAPolicy(
        input_dim=10, d_model=96, n_heads=6, n_layers=3, clip_c=10.0,
        use_cond=True, use_attn=True, use_dyn_ctx=True,
    )
    ck = torch.load(ckpt_path, map_location="cpu")
    model.load_state_dict(ck["model"])
    n_params = sum(p.numel() for p in model.parameters())
    assert n_params == 337923


def test_policy_forward_shape():
    model = WECAPolicy(
        input_dim=10, d_model=96, n_heads=6, n_layers=3, clip_c=10.0,
        use_cond=True, use_attn=True, use_dyn_ctx=True,
    )
    model.eval()
    B, M = 2, 12
    feats = torch.randn(B, M, 10)
    pref = torch.tensor([[0.2, 0.8], [0.7, 0.3]], dtype=torch.float32)
    with torch.no_grad():
        hl, hg, hn, kn = model.encode(feats, pref)
        ctx = torch.zeros(B, 4)
        feas = torch.ones(B, M, dtype=torch.bool)
        quals = torch.rand(B, M)
        st_n = torch.rand(B, M)
        sl_n = torch.rand(B, M)
        logits = model.step_logits(hl, hg, model.start_tok.expand(B, -1), kn, ctx, feas, quals, st_n, sl_n)
    assert logits.shape == (B, M)
    assert torch.isfinite(logits).all()
