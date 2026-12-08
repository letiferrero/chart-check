# SigLIP Base: recorded sources and results

The SigLIP part of `notebooks/Chart_Check_complete.ipynb`. Letizia Ferrero's original
notebook (`04_siglip_complete.ipynb`) and its helpers are archived in
`gs://charts_models/siglip/shared_protocol/notebook/`; the checkpoints and
predictions of A, B and C are in `gs://charts_models/siglip/shared_protocol/`.

- `recorded_source/`: the training code as it ran on the team's Workbench
  (`real_only.py` for B, `sequential.py` for C, whose synthetic stage is A).
  The complete notebook runs it unchanged through
  `src/chart_check/experiments/siglip_runner.py`, which only points
  its `/home/jupyter` paths at this machine and keeps backups local.
- `protocol/`: the memberships it used (identical to `protocol/` at the repository root)
  and `team_real_split.csv`, the locked real split.
- `results/`: measured reports, histories and checkpoint/cache identities (no weights).

The order is A: 10k synthetic only; B: 1,708 real only; C: the same 10k
synthetic followed by the same 1,708 real images. A is C's binary-selected
synthetic-stage checkpoint; it is not trained separately. B uses category
positive weights; A/C do not, so C vs B is not a pure initialisation ablation.
No test threshold tuning or checkpoint reselection was used.
