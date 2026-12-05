"""Command line: ``python -m chart_check.training <command> [options]``.

Commands:

- ``check-data``  count the Arrow charts, check label names and the team id map
- ``audit``       leak check of one split (shared websites / near-duplicates)
- ``train``       one experiment
- ``grid``        a named set of experiments (``--dry-run`` = list + time estimate)
- ``evaluate``    score a run's best checkpoint again
- ``compare``     table of finished runs; paired comparison of two setups
- ``ensemble``    average the predictions of several runs
- ``export``      write (and optionally upload) a run's weights for the API

Examples::

    python -m chart_check.training check-data --data-root data/arrow
    python -m chart_check.training train --model efficientnet_b0 --split track2 --recipe real --seed 42
    python -m chart_check.training grid --preset setups --models efficientnet_b0 siglip_base --dry-run
    python -m chart_check.training compare --a siglip_base_track2_synth_then_real --b siglip_base_track2_real
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from chart_check.training.config import (
    LABEL_VERSIONS,
    MODELS,
    PRECISIONS,
    RECIPES,
    SPLITS,
    ExperimentConfig,
    GpuProfile,
    write_json_atomic,
)

logger = logging.getLogger("chart_check.training")
DEFAULT_DATA_ROOT = "data/arrow"
DEFAULT_RUNS_ROOT = "runs"
# The same names as ExperimentGrid.PRESETS (checked in the tests): importing
# grid here would load pandas for every command.
GRID_PRESETS = ["setups", "curve", "mix", "team_protocol", "model_size", "reference", "smoke"]


# Argument groups -----------------------------------------------------------------


def _add_paths(parser: argparse.ArgumentParser) -> None:
    """Folder options shared by most commands."""
    parser.add_argument("--data-root", default=None, help="folder with real/, synth_13855/, synth_all/ (default data/arrow)")
    parser.add_argument("--runs-root", default=None, help="one sub-folder per run is written here (default runs)")
    parser.add_argument("--cache-root", default=None, help="SigLIP prefix cache (default: <runs-root>/_cache)")
    parser.add_argument("--team-split-csv", default=None, help="protocol/team_real_split.csv (split team_1708)")
    parser.add_argument("--synthetic-metadata", default=None, help="misviz_synth.json (manifest pools)")


def _add_machine(parser: argparse.ArgumentParser) -> None:
    """Hardware options shared by train and grid."""
    parser.add_argument("--precision", choices=PRECISIONS, default=None, help="auto (default) = bf16 if supported, else fp32")
    parser.add_argument("--num-workers", type=int, default=None, help="DataLoader workers (default 4 on GPU, 0 on CPU)")
    parser.add_argument("--no-prefix-cache", action="store_true", help="SigLIP: recompute the frozen blocks every epoch")


def _add_experiment(parser: argparse.ArgumentParser) -> None:
    """Every ExperimentConfig field as an option (None = model preset)."""
    parser.add_argument("--config", default=None, help="read settings from a config.json (options override it)")
    parser.add_argument("--model", choices=MODELS, default=None)
    parser.add_argument("--recipe", choices=RECIPES, default=None)
    parser.add_argument("--split", choices=SPLITS, default=None)
    parser.add_argument("--synthetic-pool", default=None, help="sample_11997 | all_46164 | manifest:<path.jsonl>")
    parser.add_argument("--mix-ratio", type=float, default=None, help="mix: synthetic charts per real chart")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--label-version", choices=LABEL_VERSIONS, default=None)
    for name, kind in (("epochs", int), ("synthetic-epochs", int), ("warmup-epochs", int),
                       ("encoder-lr", float), ("head-lr", float), ("synthetic-encoder-lr", float),
                       ("synthetic-head-lr", float), ("batch-size", int), ("accumulation", int),
                       ("image-size", int), ("trainable-blocks", int), ("patience", int),
                       ("validation-fold", int), ("smoke-charts", int)):
        parser.add_argument(f"--{name}", type=kind, default=None)
    parser.add_argument("--category-pos-weight", action="store_true", help="weight rare issues more")
    parser.add_argument("--selection", choices=["best", "last"], default=None,
                        help="best = best validation epoch (default, the team's protocol); "
                             "last = all epochs at a constant rate, final weights (the Keras reference)")
    parser.add_argument("--train-on-validation", action="store_true",
                        help="also train on the validation charts (needs --selection last)")
    parser.add_argument("--no-pretrained", action="store_true", help="random initial weights (tests)")
    parser.add_argument("--smoke", action="store_true", help="a few charts, 1 epoch: test the code on a CPU")
    parser.add_argument("--name", default=None, help="run folder name instead of the automatic one")


def _config_from_args(args: argparse.Namespace) -> ExperimentConfig:
    """Merge --config file, then the options given on the command line."""
    values: dict[str, Any] = {}
    if args.config:
        values.update(ExperimentConfig.from_json(args.config).to_dict())
    fields = {f.name for f in dataclasses.fields(ExperimentConfig)}
    for name in fields:
        value = getattr(args, name, None)
        if value is not None:
            values[name] = value
    # Flags that switch a default off/on.
    if getattr(args, "no_prefix_cache", False):
        values["prefix_cache"] = False
    if getattr(args, "no_pretrained", False):
        values["pretrained"] = False
    if getattr(args, "smoke", False):
        values["smoke"] = True
    if getattr(args, "train_on_validation", False):
        values["train_on_validation"] = True
    if getattr(args, "category_pos_weight", False):
        values["category_pos_weight"] = True
    return ExperimentConfig(**values)


# Commands ------------------------------------------------------------------------


def _cmd_check_data(args: argparse.Namespace) -> int:
    """Counts, label names and the team id map."""
    from chart_check.training.data.sources import ArrowChartStore, TeamIdMap, metadata_frame
    from chart_check.training.labels import ARROW_TO_ISSUE

    store = ArrowChartStore(args.data_root or DEFAULT_DATA_ROOT)
    report = store.check()
    # Every issue name in every label column must be one of the 12.
    labels: Counter[str] = Counter()
    for folder, split, columns in (("real", "all", ("misleader", "misleader_v2", "misleader_v3")),
                                   ("synth_13855", "train", ("misleader",)), ("synth_all", "train", ("misleader",))):
        if folder in report["counts"]:
            data = getattr(store, {"real": "real", "synth_13855": "synth_sample", "synth_all": "synth_all"}[folder])[split]
            for column in columns:
                for issues in metadata_frame(data, [column])[column]:
                    labels.update(issues)
    unknown = sorted(set(labels) - set(ARROW_TO_ISSUE))
    report["issue_counts"] = dict(sorted(labels.items()))
    if unknown:
        report["problems"].append(f"unknown issue names: {unknown}")
    if "real" in report["counts"]:
        team_map = TeamIdMap.from_store(store)
        report["team_id_map"] = {"rule": "real/<hf_split>/<i> = i-th misviz.json entry of that split",
                                 "examples": {i: team_map.to_misviz_index(i) for i in
                                              ("real/train/0", "real/validation/34", "real/test/147")}}
        if args.misviz_json:
            # Cross-check: the map from misviz.json must give the same answer for every id.
            other = TeamIdMap.from_misviz_json(args.misviz_json)
            same = other.order == team_map.order
            report["team_id_map"]["matches_misviz_json"] = same
            if not same:
                report["problems"].append("team id map differs from misviz.json order")
        if args.team_split_csv:
            present = set(metadata_frame(store.real["all"], ["misviz_index"]).misviz_index.astype(int))
            split = team_map.read_split_csv(args.team_split_csv, present)
            report["team_split"] = {
                role: {"charts": int((split.split == role).sum()),
                       "in_arrow": int(((split.split == role) & split.in_arrow).sum())}
                for role in ("train", "validation", "test")}
    print(json.dumps(report, indent=2))
    return 1 if report["problems"] else 0


def _cmd_audit(args: argparse.Namespace) -> int:
    """Leak check of one split."""
    from chart_check.training.data.sources import ArrowChartStore
    from chart_check.training.data.splits import SplitAudit, SplitPlan

    store = ArrowChartStore(args.data_root or DEFAULT_DATA_ROOT)
    split = SplitPlan(args.split, args.validation_fold or 0, args.team_split_csv).resolve(store)
    audit = SplitAudit({"train": split.train, "val": split.val, "test": split.test})
    report = audit.run()
    report["notes"] = split.notes
    audit.log(report)
    path = Path(args.runs_root or DEFAULT_RUNS_ROOT) / "_audits" / f"{args.split}.json"
    audit.save(report, path)
    print(json.dumps({"split": args.split, "sizes": split.sizes(), "verdict": report["verdict"],
                      "problems": report["problems"], "pairs": report["pairs"], "saved": str(path)}, indent=2))
    return 0


def _cmd_train(args: argparse.Namespace) -> int:
    """One experiment."""
    from chart_check.training.experiment import Experiment

    config = _config_from_args(args)
    run_dir = Experiment(config).run()
    print(run_dir)
    return 0


def _cmd_grid(args: argparse.Namespace) -> int:
    """A named grid: list + estimate, then run (unless --dry-run)."""
    from chart_check.training.grid import ExperimentGrid

    base = {k: v for k, v in {
        "data_root": args.data_root, "runs_root": args.runs_root, "cache_root": args.cache_root,
        "team_split_csv": args.team_split_csv, "synthetic_metadata": args.synthetic_metadata,
        "precision": args.precision, "num_workers": args.num_workers,
        "prefix_cache": False if args.no_prefix_cache else None,
    }.items() if v is not None}
    grid = ExperimentGrid(args.preset, base, models=args.models, seeds=args.seeds, team_manifest=args.team_manifest)
    gpu = GpuProfile.detect()
    table = grid.estimate(gpu)
    print(f"Grid {args.preset} on {gpu.describe()}: {len(table)} runs, {int(table.done.sum())} already done")
    print(table.to_string(index=False))
    todo = table[~table.done & table.skip_reason.isna()]
    print(f"Rough upper bound for the {len(todo)} runs to do: {todo.hours_up_to.sum():.1f} h")
    if args.dry_run:
        return 0
    status = grid.run(gpu, stop_on_error=args.stop_on_error)
    failed = [name for name, s in status["runs"].items() if s["status"] == "failed"]
    return 1 if failed else 0


def _cmd_evaluate(args: argparse.Namespace) -> int:
    """Score a run's best.pt again."""
    from chart_check.training.experiment import Experiment

    run_dir = Path(args.run)
    config = ExperimentConfig.from_json(run_dir / "config.json")
    config = dataclasses.replace(config, runs_root=str(run_dir.parent), data_root=args.data_root or config.data_root)
    metrics = Experiment(config).evaluate_only()
    print(json.dumps({"test": metrics["test"]["ours"]}, indent=2, default=str))
    return 0


def _cmd_compare(args: argparse.Namespace) -> int:
    """Table of runs, and optionally a paired comparison."""
    from chart_check.training.compare import RunComparison

    comparison = RunComparison(args.runs_root)
    table = comparison.table()
    if table.empty:
        print(f"No finished run in {args.runs_root}")
        return 1
    print(table.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    if args.out:
        table.to_csv(args.out, index=False)
    result = None
    if args.a and args.b:
        result = comparison.compare_setups(args.a, args.b, n=args.resamples)
    elif args.pair:
        result = comparison.paired(args.pair[0], args.pair[1], n=args.resamples)
    if result is not None:
        print(json.dumps(result, indent=2))
        if args.save:
            write_json_atomic(args.save, result)
    return 0


def _cmd_ensemble(args: argparse.Namespace) -> int:
    """Average several runs' predictions."""
    from chart_check.training.compare import ensemble

    metrics = ensemble(args.runs_root, args.runs, args.name)
    print(json.dumps({"test": metrics["test"]["ours"]}, indent=2, default=str))
    return 0


def _cmd_export(args: argparse.Namespace) -> int:
    """Export (and upload when asked)."""
    from chart_check.training.export import Exporter

    exporter = Exporter(args.run)
    print(exporter.export())
    if args.upload:
        exporter.upload(args.upload)
    return 0


# Parser --------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    """The argparse parser with one sub-command per action."""
    parser = argparse.ArgumentParser(prog="python -m chart_check.training", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-v", "--verbose", action="store_true", help="debug logging")
    commands = parser.add_subparsers(dest="cmd", required=True)

    check = commands.add_parser("check-data", help="count charts, check labels and the team id map")
    _add_paths(check)
    check.add_argument("--misviz-json", default=None, help="misviz.json, to cross-check the team id map")
    check.set_defaults(func=_cmd_check_data)

    audit = commands.add_parser("audit", help="leak check of one split")
    _add_paths(audit)
    audit.add_argument("--split", choices=SPLITS, required=True)
    audit.add_argument("--validation-fold", type=int, default=0)
    audit.set_defaults(func=_cmd_audit)

    train = commands.add_parser("train", help="one experiment")
    _add_paths(train)
    _add_machine(train)
    _add_experiment(train)
    train.set_defaults(func=_cmd_train)

    grid = commands.add_parser("grid", help="a named set of experiments")
    _add_paths(grid)
    _add_machine(grid)
    grid.add_argument("--preset", required=True, choices=GRID_PRESETS)
    grid.add_argument("--models", nargs="+", choices=MODELS, default=None)
    grid.add_argument("--seeds", nargs="+", type=int, default=None)
    grid.add_argument("--team-manifest", default=None, help="the team's synthetic_train_10k.jsonl")
    grid.add_argument("--dry-run", action="store_true", help="list the runs and the time estimate only")
    grid.add_argument("--stop-on-error", action="store_true")
    grid.set_defaults(func=_cmd_grid)

    evaluate = commands.add_parser("evaluate", help="score a run's best checkpoint again")
    evaluate.add_argument("--run", required=True, help="runs/<run_name>")
    evaluate.add_argument("--data-root", default=None)
    evaluate.set_defaults(func=_cmd_evaluate)

    compare = commands.add_parser("compare", help="table of runs; paired comparison")
    compare.add_argument("--runs-root", default="runs")
    compare.add_argument("--a", default=None, help="setup A: a run name without _s<seed>")
    compare.add_argument("--b", default=None, help="setup B: a run name without _s<seed>")
    compare.add_argument("--pair", nargs=2, default=None, metavar=("RUN_A", "RUN_B"), help="two single runs")
    compare.add_argument("--resamples", type=int, default=300)
    compare.add_argument("--out", default=None, help="also write the table as CSV")
    compare.add_argument("--save", default=None, help="write the paired result as JSON")
    compare.set_defaults(func=_cmd_compare)

    ens = commands.add_parser("ensemble", help="average several runs")
    ens.add_argument("--runs-root", default="runs")
    ens.add_argument("--runs", nargs="+", required=True)
    ens.add_argument("--name", required=True, help="folder name of the ensemble")
    ens.set_defaults(func=_cmd_ensemble)

    export = commands.add_parser("export", help="weights for the API")
    export.add_argument("--run", required=True, help="runs/<run_name>")
    export.add_argument("--upload", default=None, help="gs://charts_models/<run>/ (only when given)")
    export.set_defaults(func=_cmd_export)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Parse the command line, set up logging once, run the command."""
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(name)s %(levelname)s %(message)s")
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
