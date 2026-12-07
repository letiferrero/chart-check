"""Command line of the chart gate: python -m chart_check.gate {build,embed,fit,evaluate,all}.

Examples:
    # Small CPU run (a few minutes):
    uv run --group gate python -m chart_check.gate all --out data/gate \\
        --data-root data/arrow --tables-dir data/misviz_synth/vis_output/data_tables \\
        --real 200 --synth 100 --imagenet 300 --rvl 150 --tables 150 --text 50

    # Full run on a GPU (Workbench): the defaults (~10,000 ImageNet photos).
    uv run --group gate python -m chart_check.gate all --out data/gate --device cuda

See docs/gate.md.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from chart_check.gate.model import DEFAULT_TARGET_FRR
from chart_check.gate.pipeline import GatePipeline
from chart_check.gate.sources import (
    ChartQAImages,
    ImageNetPhotos,
    ImageSource,
    MisvizRealCharts,
    MisvizSynthCharts,
    RenderedTables,
    RvlCdipDocuments,
    TextPages,
)

logger = logging.getLogger("chart_check.gate")


def _limit(value: str) -> int | None:
    """Parse a per-source limit: a count, or "all"."""
    return None if value == "all" else int(value)


def make_sources(args: argparse.Namespace) -> list[ImageSource]:
    """Create the sources asked for on the command line (a limit of 0 leaves one out).

    Args:
        args: Parsed arguments of the build step.

    Returns:
        The sources, positives first.
    """
    sources: list[ImageSource] = [
        MisvizRealCharts(args.data_root, split=args.real_split, limit=args.real),
        MisvizSynthCharts(args.data_root, limit=args.synth),
        ChartQAImages(limit=args.chartqa, seed=args.seed),
        ImageNetPhotos(limit=args.imagenet, fallback=args.imagenet_fallback, seed=args.seed),
        RvlCdipDocuments(limit=args.rvl, seed=args.seed),
        RenderedTables(args.tables_dir, limit=args.tables),
        TextPages(args.tables_dir, limit=args.text),
    ]
    return [source for source in sources if source.limit != 0]


def _cmd_build(args: argparse.Namespace) -> None:
    """Write the pictures and manifests of every source."""
    summary = GatePipeline(args.out).build(make_sources(args), force=args.force)
    print(json.dumps(summary, indent=2))


def _cmd_embed(args: argparse.Namespace) -> None:
    """Embed the built pictures with the frozen SigLIP base."""
    GatePipeline(args.out).embed(device=args.device, batch_size=args.batch_size)


def _cmd_fit(args: argparse.Namespace) -> None:
    """Fit the head and set its threshold on validation."""
    gate = GatePipeline(args.out).fit(target_frr=args.target_frr, population=args.threshold_on,
                                      zero_shot=not args.no_zero_shot, seed=args.seed)
    print(f"gate: {Path(args.out) / 'gate'} (threshold {gate.threshold:.4f})")


def _cmd_evaluate(args: argparse.Namespace) -> None:
    """Write the test report of the head and the zero-shot baseline."""
    for report in GatePipeline(args.out).evaluate(split=args.split):
        print(report.to_markdown())


def _cmd_all(args: argparse.Namespace) -> None:
    """build, embed, fit and evaluate in one go."""
    _cmd_build(args)
    _cmd_embed(args)
    _cmd_fit(args)
    _cmd_evaluate(args)


def build_parser() -> argparse.ArgumentParser:
    """Return the argument parser with its five subcommands."""
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--out", type=Path, default=Path("data/gate"),
                        help="work folder for pictures, embeddings, the gate and the report (default data/gate)")
    common.add_argument("--seed", type=int, default=0, help="seed of sampling and fitting (default 0)")

    build = argparse.ArgumentParser(add_help=False)
    build.add_argument("--data-root", type=Path, default=Path("data/arrow"),
                       help="folder with real/ and synth_13855/ (a copy of gs://charts_project/data-chart-check/arrow)")
    build.add_argument("--tables-dir", type=Path, default=Path("data/misviz_synth/vis_output/data_tables"),
                       help="Misviz-synth CSV data tables, for rendered tables and text pages")
    build.add_argument("--real-split", default="track2_train",
                       help="the classifier's TRAINING split of real charts (default track2_train)")
    for name, default, what in (
        ("real", "all", "real Misviz charts"),
        ("synth", "3000", "Misviz-synth charts"),
        ("chartqa", "0", "ChartQA charts (GPL-3.0, training only; 0 = off)"),
        ("imagenet", "10000", "ImageNet (or Imagenette) photos"),
        ("rvl", "2500", "RVL-CDIP documents (about 2,500 available)"),
        ("tables", "2000", "rendered data tables"),
        ("text", "500", "rendered text pages"),
    ):
        build.add_argument(f"--{name}", type=_limit, default=_limit(default), metavar="N",
                           help=f"how many {what} (a number or 'all'; default {default})")
    build.add_argument("--imagenet-fallback", choices=("imagenette", "none"), default="imagenette",
                       help="what to use when ImageNet is gated for this account (default imagenette)")
    build.add_argument("--force", action="store_true", help="rebuild sources that were built already")

    embed = argparse.ArgumentParser(add_help=False)
    embed.add_argument("--device", default="auto", help="auto, cpu or cuda (default auto)")
    embed.add_argument("--batch-size", type=int, default=16, help="pictures per forward pass (default 16)")

    fit = argparse.ArgumentParser(add_help=False)
    fit.add_argument("--target-frr", type=float, default=DEFAULT_TARGET_FRR,
                     help="allowed false-reject rate on validation charts (default 0.01)")
    fit.add_argument("--threshold-on", choices=("real", "charts"), default="real",
                     help="validation charts that set the threshold (default real Misviz charts)")
    fit.add_argument("--no-zero-shot", action="store_true", help="skip the zero-shot baseline")

    evaluate = argparse.ArgumentParser(add_help=False)
    evaluate.add_argument("--split", default="test", choices=("test", "val"), help="split to report (default test)")

    parser = argparse.ArgumentParser(prog="python -m chart_check.gate", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="cmd", required=True)
    commands.add_parser("build", parents=[common, build], help="write pictures and manifests").set_defaults(
        func=_cmd_build)
    commands.add_parser("embed", parents=[common, embed], help="embed the pictures").set_defaults(func=_cmd_embed)
    commands.add_parser("fit", parents=[common, fit], help="fit the head, set the threshold").set_defaults(
        func=_cmd_fit)
    commands.add_parser("evaluate", parents=[common, evaluate], help="test report").set_defaults(
        func=_cmd_evaluate)
    commands.add_parser("all", parents=[common, build, embed, fit, evaluate],
                        help="build, embed, fit and evaluate").set_defaults(func=_cmd_all)
    return parser


def main(argv: list[str] | None = None) -> None:
    """Parse the arguments and run the subcommand."""
    # Warnings from every library, progress from the gate only: the Hub and
    # HTTP libraries log every request at INFO.
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    logging.getLogger("chart_check").setLevel(logging.INFO)
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
