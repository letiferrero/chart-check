"""The chart gate: answers "is this image a chart?" before Chart Check classifies it.

The gate is a small logistic-regression head on the frozen embedding of the
same pinned SigLIP base the deployed classifier uses. Photos, documents,
tables and plain text should be rejected; charts should pass.

Modules:
    sources: where the training images come from (charts and non-charts).
    dataset: writes the images and a manifest per source to disk.
    embed: the frozen SigLIP embedder, with a resumable embedding cache.
    model: the trained head (ChartGate) and the zero-shot baseline.
    evaluate: the test report (false rejects, false accepts, ROC-AUC).
    pipeline: the build -> embed -> fit -> evaluate steps the CLI runs.

Run ``python -m chart_check.gate --help`` and read docs/gate.md.
"""
