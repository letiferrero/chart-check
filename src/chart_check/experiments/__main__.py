"""Command line: ``python -m chart_check.experiments <command> [options]``.

The same steps as notebooks/Chart_Check_complete.ipynb, without the notebook.

Commands:

- ``check``     protocol checks; download and verify the nine checkpoints and their predictions
- ``report``    every table (CSV) and figure (PNG) of the notebook, into one folder
- ``download``  the real and synthetic data into raw_data/ (needs Hugging Face access)
- ``rerun``     run the nine checkpoints again on the real test charts (needs the real data)
- ``train``     re-train a family with its recorded code, into runs/ (needs the data and a GPU)

Examples::

    python -m chart_check.experiments check
    python -m chart_check.experiments report --out reports/
    python -m chart_check.experiments train cnn --regimes B C
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path


def _cmd_check(args) -> int:
    from . import analysis as A
    from . import protocol as P

    checks = P.checks()
    print(checks.to_string())
    if not checks.passed.all():
        print("A protocol check failed.", file=sys.stderr)
        return 1
    print(A.checkpoints().to_string())
    targets = A.check_predictions(A.predictions())
    print(f"All 9 prediction files: the same {len(targets)} test charts in the same order, "
          f"labels equal to the protocol ({int(targets[:, 0].sum())} misleading).")
    return 0


def _cmd_report(args) -> int:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from . import analysis as A
    from . import drawn, plots, protocol as P, website as W

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    plots.style()

    def table(frame, name):
        frame.to_csv(out / f"{name}.csv")
        print("wrote", out / f"{name}.csv")

    def figure(fig, name):
        fig.savefig(out / f"{name}.png", bbox_inches="tight")
        plt.close(fig)
        print("wrote", out / f"{name}.png")

    labels = P.labels()
    predictions, validation = A.predictions(), A.predictions("validation")
    targets = A.check_predictions(predictions)
    results = A.results(predictions, targets)
    intervals = A.bootstrap_intervals(predictions, targets, args.bootstrap)
    histories = A.histories()

    table(P.summary(), "protocol_summary")
    table(A.results_table(results), "test_results")
    table(A.intervals_table(results, intervals), "test_results_intervals")
    table(A.validation_table(validation), "validation_results")
    table(A.per_category_table(predictions, targets, labels), "per_category_f1")
    table(A.ranking_table(predictions, targets), "ranking")
    table(A.paired_comparisons(predictions, targets, samples=args.bootstrap), "paired_comparisons")
    table(A.domain_gap(histories, validation, results), "domain_gap")
    table(W.extreme_scores(predictions, targets), "website_extreme_scores")
    calibration, curves = W.calibration(predictions, validation)
    table(calibration, "website_calibration")
    table(W.agreement(predictions, targets), "website_agreement")
    table(W.truncated_warnings(predictions, targets, labels), "website_truncated_warnings")
    if args.with_models:
        table(W.drawn_pairs_scores(drawn.pairs(), labels), "website_drawn_pairs")

    figure(plots.metric_bars(results, intervals, A.INTERVAL_METRICS,
                             "Test results: three families × three training regimes"), "test_results")
    for column, ylabel, title, name in [
            ("val_binary_macro_f1", "binary macro-F1", "Validation binary macro-F1 (the selection metric)", "curves_binary"),
            ("val_category_macro_f1", "category macro-F1", "Validation category macro-F1 (on misleading charts)", "curves_categories"),
            ("train_loss", "training loss", "Training loss (binary + conditional category BCE)", "curves_loss")]:
        figure(plots.learning_curves(histories, column, ylabel, title), name)
    figure(plots.category_f1(predictions, labels, "Per-category F1 on the misleading test charts"), "categories")
    figure(plots.roc_pr(predictions), "roc_pr")
    figure(plots.confusion_matrices(predictions), "confusion")
    figure(plots.reliability(curves, "Calibration on the real test (closer to the diagonal = better)"), "calibration")
    return 0


def _cmd_download(args) -> int:
    from . import launch as L
    L.download_real()
    L.download_synthetic()
    return 0


def _cmd_rerun(args) -> int:
    from . import analysis as A
    from . import protocol as P

    if P.real_dataset() is None:
        print("The real data is not in", P.REAL_DATA, "- run the download command first.", file=sys.stderr)
        return 1
    print(A.rerun_inference(args.images).to_string())
    return 0


def _cmd_train(args) -> int:
    from . import analysis as A
    from . import launch as L
    from . import protocol as P

    if args.family == "cnn":
        for regime in args.regimes:
            L.train_cnn(regime)
    elif args.family == "efficientnet":
        L.train_efficientnet()
    else:
        L.train_siglip()
    retrained = L.new_checkpoints()
    if retrained and P.real_dataset() is not None:
        print(A.compare_retrained(A.predictions(), retrained).to_string())
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m chart_check.experiments", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="cmd", required=True)

    commands.add_parser("check", help="protocol checks, checkpoints and predictions").set_defaults(func=_cmd_check)

    report = commands.add_parser("report", help="every table and figure of the notebook")
    report.add_argument("--out", default="reports", help="output folder (default: reports/)")
    report.add_argument("--bootstrap", type=int, default=2000, help="bootstrap resamples")
    report.add_argument("--with-models", action="store_true",
                        help="also load the three website models to score the drawn pairs")
    report.set_defaults(func=_cmd_report)

    commands.add_parser("download", help="real and synthetic data into raw_data/").set_defaults(func=_cmd_download)

    rerun = commands.add_parser("rerun", help="run the nine checkpoints again on the real test charts")
    rerun.add_argument("--images", type=int, default=500)
    rerun.set_defaults(func=_cmd_rerun)

    train = commands.add_parser("train", help="re-train one family into runs/")
    train.add_argument("family", choices=["cnn", "efficientnet", "siglip"])
    train.add_argument("--regimes", nargs="+", choices=["A", "B", "C"], default=["A", "B", "C"],
                       help="CNN only (EfficientNet and SigLIP train all three)")
    train.set_defaults(func=_cmd_train)
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
