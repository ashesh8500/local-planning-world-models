# When Can Local Planning Replace Search in World Models?

Code, benchmark harnesses, and result ledgers accompanying the preprint **"When Can Local Planning Replace Search in World Models?"**.

## Repository Layout

```text
.
├── planners/
│   ├── ray_gn.py                        # Forward-only Ray-GN and Coarse->Ray-GN (3D RoboJEPA)
│   ├── solvers_core.py                  # Forward-only Ray-GN, GN-1x, Coarse->Ray-GN, CEM, margin decomposition
│   ├── core.py                          # RoboJEPA action/workspace primitives
│   └── probe_geometry.py                # RoboJEPA environment and cost interface
├── benchmarks/
│   ├── pusht_fidelity_phase.py          # Section 4.2: Controlled 2D PushT smooth-vs-rough & F_t interpolation
│   ├── robojepa_3d_replay_ladder.py     # Section 4.3: 3D RoboJEPA 300M 3-stratum replay & 4x3 oracle ladder
│   ├── hardware_and_palm_frontier.py    # Section 4.4: fp32 hardware survey, D_u sweep, PALM/CEM frontier
│   ├── robojepa_hardware_profile.py     # Section 4.4: RoboJEPA 300M/1B fp32 VRAM & timing benchmark
│   └── robojepa_fairness_isolation.py   # Appendix A: 2x2 Radius x Patch factorial & 6-arm ray-sweep isolation
├── results/
│   ├── pusht_fidelity_phase.json        # Audited PushT fidelity ledger (n=40 + 20D slice)
│   ├── robojepa_3d_replay_ladder.json   # Audited 3D RoboJEPA ledger (1,440 replays + 192 episodes)
│   ├── hardware_and_palm_frontier.json  # Audited fp32 hardware & PALM frontier ledger
│   └── robojepa_fairness_isolation.json # Audited 3D fairness & ray-sweep isolation ledger
└── scripts/
    ├── verify_paper_numbers.py          # Recompute and verify all main tables & exact p-values from results/
    └── reproduce_figures.py             # Regenerate all publication PDF/PNG figures from results/
```

## Quick Verification (CPU Only, < 10 seconds)

Verify every main table entry, effect size, and exact non-parametric test directly from the audited JSON ledgers:

```bash
python3 scripts/verify_paper_numbers.py
```

Regenerate all publication figures (vector PDF + 300 DPI PNG) into `figures/`:

```bash
python3 scripts/reproduce_figures.py
```

## Re-Running Benchmarks from Pretrained Checkpoints

Benchmark scripts expect the upstream world-model repositories and pretrained checkpoints to be installed separately under their respective licenses:

- **2D PushT & Wall (`benchmarks/pusht_fidelity_phase.py`, `benchmarks/hardware_and_palm_frontier.py`):** requires [DINO-WM](https://github.com/gaoyuezhou/dino_wm), [Temporal Straightening](https://github.com/yingwang-ml/temporal-straightening), and [LeWorldModel](https://github.com/lucas-maes/le-wm) / `stable_worldmodel` datasets and checkpoints. Pass `--data_root`, `--work_root`, and `--shared_root` to point to local checkpoint directories.
- **3D RoboJEPA (`benchmarks/robojepa_3d_replay_ladder.py`, `benchmarks/robojepa_hardware_profile.py`, `benchmarks/robojepa_fairness_isolation.py`):** requires the upstream RoboJEPA codebase and RoboCasa simulation environment. Set `ROBOJEPA_ROOT` or pass `--out` to direct outputs.

## License

Released under the [MIT License](LICENSE). Upstream world-model checkpoints and simulators remain governed by their respective licenses.
