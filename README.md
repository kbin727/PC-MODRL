# PC-MODRL for Multi-Objective Multi-Satellite AEOS Scheduling

Code and experiment logs for *"Scalable End-to-End Multi-Objective Reinforcement Learning for Multi-Satellite Agile Earth Observation Scheduling"* (IEEE TAES, TAES-2026-0534).

## Requirements

- Python 3.10+
- PyTorch 2.1+ (CUDA recommended)
- NumPy, SciPy, Numba, pymoo >= 0.6.1, pandas, PyYAML
- Optional: Gurobi (`gurobipy`) for exact reference fronts in Table IV

Install dependencies:

```bash
pip install -r requirements.txt
```

## Layout

```text
src/moma_aeos/
  data.py              EOS-Bench instance structures and loaders
  model.py             Objectives, quality mappings, schedule verifier
  metrics.py           Hypervolume (HV) and IGD
  network.py           Linear attention and FiLM modules
  weca_ar.py           PC-MODRL policy and Numba earliest-gap insertion kernel
  moea_baselines.py    pymoo MOEAs sharing the same insertion decoder
  exact_gurobi.py      Gurobi MILP (epsilon-constraint and AWS)
scripts/
  generate_eos_suite.py       Build test instances from EOS-Bench orbits
  build_weca_target_bank.py   Build disjoint multi-scale training pool
  train_moma_v2_audited.py    Train PC-MODRL (86,400 episodes, 3-scale val)
  eval_moma_ns16.py           Evaluate trained policy on all 81 instances
  run_monp100_transfer.py     MONP baseline (100 parameter-transfer models)
  run_scale81_stag50.py       MOEA baselines (NSGA-II, SPEA2, SMS-EMOA, MOEA/D)
  run_exact_fronts.py         Gurobi exact reference fronts
  run_key_ablations.py        Train ablation variants
  eval_ablations_all81.py     Evaluate ablations on all 81 instances
  trace_s20_t800_stag50.py    Full 300-gen convergence trace on S20-T800
models/
  moma_drl_best.pth           Trained PC-MODRL weights (337,923 params)
results/                      Final CSV tables and training logs
tests/
  test_smoke.py               Basic tests for HV, model, and environment
```

## Quick Start

Run smoke tests:

```bash
pytest -q tests/test_smoke.py
```

Note: scripts under `scripts/` assume EOS-Bench constellation files from [EOS-Bench](https://github.com/Ethan19YQ/EOS-Bench) placed in `data/eosbench/input` (or pointed to by the `EOS_BENCH_INPUT` environment variable).

1. Build the disjoint training set and train PC-MODRL:

```bash
python scripts/build_weca_target_bank.py
python scripts/train_moma_v2_audited.py
```

2. Evaluate the trained policy and baselines on the 81 test instances:

```bash
python scripts/eval_moma_ns16.py
python scripts/run_monp100_transfer.py
python scripts/run_scale81_stag50.py
```

3. Reproduce the exact Gurobi validation and all-81 ablation study:

```bash
python scripts/run_exact_fronts.py
python scripts/eval_ablations_all81.py
```

## Saved Results

- `results/scale81_v2_ns16_vs_300g.csv`: Table V (81 instances, 100 preferences / sub-models / individuals; PC-MODRL mean HV 0.5852, IGD 0.0010, runtime 26.9 s).
- `results/scale81_v2_vs_15s.csv`: 15 s online comparison (single-start PC-MODRL, 68/81 HV wins).
- `results/ablation_all81.csv`: Table VI (81-instance ablation study).
- `results/step_log.csv`, `results/val_log.csv`: Fig. 4 training and 3-scale validation logs (86,400 episodes).
- `results/s20_t800_scale81_full300_trace.csv`, `results/s20_t800_scale81_drl_ns16_trace.csv`: Fig. 7 convergence traces.
