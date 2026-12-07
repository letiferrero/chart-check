# Final SigLIP Base experiments

Open `../04_siglip_complete.ipynb`. Run All reads verified saved reports and produces tables/plots without downloads, model loading, feature extraction or training. Only NumPy, pandas, matplotlib and IPython are needed for report viewing. Heavy dependencies and first-run recipes are documented in the notebook.

The order is A: 10k synthetic only; B: 1,708 real only; C: the same 10k synthetic followed by the same 1,708 real images. All primary results use the same fixed 500-image real test. A reuses C's binary-selected synthetic-stage checkpoint; it is not retrained. The retired larger synthetic experiment is not part of this package.

`protocol/` contains exact metadata memberships, category order and selection policy, not images. `results/` contains measured reports, histories and checkpoint/cache identities, not weights. `recorded_source/` preserves the B/C training implementation and the new synthetic-only evaluation source. The small `run.py` compatibility adapter supplies synthetic validation and verified private Cloud backup without depending on the retired experiment. `workflow.py` exposes cache/model recovery and explicit opt-in reproduction.

The checkpoint/cache identities were read on the original server. Weight restoration requires the trusted matching checkpoint and the pinned base model. The report remains usable without the VM or raw data. Reproduction requires the original real dataset and selected synthetic images, a suitable CUDA environment, local storage and an approved private Cloud backup URI; it never begins during default Run All.

Historical B uses category positive weights; A/C do not. This is not a pure initialization ablation. The test has been inspected in earlier experiments; treat it as a fixed held-out comparison set. No test threshold tuning or checkpoint reselection was used for these reported results. Archived `test_evaluated: false` fields describe stage completion before final test evaluation, not missing final results.

Do not deploy or overwrite website models by running this notebook. Preserve the shared raw datasets and evaluation membership. API/Drive quota failures do not imply that local or verified private-Cloud backups have been lost.

Private recovery: the verified final artifact inventory is `results/cloud_manifest.json`; `workflow.retrieve_saved_file` downloads only an explicitly selected object and verifies SHA-256. Portable pooled embeddings can be loaded independently of prefix-token caches. Storage cleanup scope is recorded in `results/storage_cleanup.json`.
