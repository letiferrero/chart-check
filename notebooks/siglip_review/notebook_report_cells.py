"""Notebook report/recovery cells, extracted for static review only.
Use the notebook to execute in order. Expensive launch recipes remain commented out.
This file is not an alternative first-time experiment launcher.
"""

# Notebook cell 5
# Keep expensive or externally writing actions disabled during an ordinary Run All.
from pathlib import Path
import os, sys, json, hashlib, importlib, platform
import numpy as np
import pandas as pd
from IPython.display import display, Markdown, Image

REBUILD_FEATURES = False
TRAIN_FROZEN = False
TRAIN_FINETUNED = False
REPEAT_TEST_INFERENCE = False
LOAD_FULL_MODELS = False

WORK_ROOT = Path(os.environ.get("SIGLIP_WORK_ROOT", "/home/jupyter" if Path("/home/jupyter").is_dir() else str(Path.cwd())))
OUTPUT_ROOT = Path(os.environ.get("SIGLIP_OUTPUT_ROOT", str(WORK_ROOT / "siglip_runs_20261202")))
SOURCE_ROOT = WORK_ROOT / "siglip_training"
LEGACY_FEATURE_ROOT = WORK_ROOT / "jupyter_artifacts" / "siglip-base-384"
TOKEN_CACHE_ROOT = WORK_ROOT / "siglip_token_cache"
RAW_ROOT = WORK_ROOT / "siglip_data" / "raw_data"
print("Python:", platform.python_version())
print("Saved experiment:", OUTPUT_ROOT)
print("Expensive operations enabled:", any([REBUILD_FEATURES, TRAIN_FROZEN, TRAIN_FINETUNED, REPEAT_TEST_INFERENCE]))


# Notebook cell 11
# Verify exact membership when the manifest is available, rather than recreating a split.
manifest_candidates = [OUTPUT_ROOT / "protocol/team_manifest.jsonl", SOURCE_ROOT / "team_manifest.jsonl"]
manifest_path = next((p for p in manifest_candidates if p.is_file()), None)
manifest = None
if manifest_path:
    assert hashlib.sha256(manifest_path.read_bytes()).hexdigest() == final_record["protocol_sha256"]
    manifest = pd.read_json(manifest_path, lines=True)
    assert len(manifest) == 50494 and manifest.image_id.is_unique
    display(manifest.groupby(["source", "split"]).size().rename("images").to_frame())
    assert "real/validation/34" not in set(manifest.image_id)
else:
    print("Manifest unavailable locally: review the documented counts; exact membership has not been reverified in this session.")


# Notebook cell 14
# Fix the category order across targets, heads, checkpoints and reports.
CATEGORIES = configs["frozen"]["category_order"]
assert len(CATEGORIES) == 12 and configs["finetuned"]["category_order"] == CATEGORIES

def encode_targets(frame):
    result = np.zeros((len(frame), 13), dtype=np.float32)
    for i, row in enumerate(frame.itertuples()):
        result[i, 0] = int(row.is_misleading)
        for category in row.misleader:
            result[i, 1 + CATEGORIES.index(category)] = 1
    assert np.array_equal(result[:, 0] > 0, result[:, 1:].any(axis=1))
    return result

display(pd.DataFrame({"output_index": range(1, 13), "category": CATEGORIES}))
if manifest is not None:
    training_rows = manifest[(manifest.source == "synthetic") & (manifest.split == "train")]
    training_targets = encode_targets(training_rows)
    assert training_targets.shape == (46164, 13)
    display(pd.DataFrame({"category": CATEGORIES, "training_positive_images": training_targets[:, 1:].sum(axis=0).astype(int)}))


# Notebook cell 17
# Inspect the actual saved preprocessing and revision record without recomputing features.
display(pd.Series(configs["frozen"]["base_extraction_config"], name="Original extraction configuration"))
display(saved_json("base_revision.json"))
feature_files = {}
for name in ["train", "synthetic_validation", "real_validation"]:
    candidates = [OUTPUT_ROOT / "features" / f"{name}_pooled.npz", TOKEN_CACHE_ROOT / f"{name}_pooled.npz"]
    feature_files[name] = next((p for p in candidates if p.is_file()), candidates[0])
for name, path in feature_files.items():
    print(name, "available" if path.is_file() else "not present in this local copy", path)


# Notebook cell 20
# Load only when embeddings are needed for further analysis or head training.
def load_saved_features(name, expected_ids=None):
    path = feature_files[name]
    with np.load(path, allow_pickle=False) as stored:
        values = {key: stored[key] for key in stored.files}
    features = values["features"]
    assert len(features) == {"train": 46164, "synthetic_validation": 1858, "real_validation": 395}[name]
    if expected_ids is None and manifest is not None:
        domain = "real" if name == "real_validation" else "synthetic"
        split = "train" if name == "train" else "validation"
        rows = manifest[(manifest.source == domain) & (manifest.split == split)]
        expected_ids = rows.image_id.tolist()
    assert expected_ids is not None, "Supply the expected manifest IDs for verified loading."
    assert features.ndim == 2 and features.shape[1] == 768
    assert features.dtype == np.float32 and np.isfinite(features).all()
    if expected_ids is not None:
        id_key = "image_ids" if "image_ids" in values else "ids"
        assert np.array_equal(values[id_key].astype(str), np.asarray(expected_ids, dtype=str))
    return values

print("Feature loader ready; no embeddings were recomputed or loaded by this cell.")


# Notebook cell 23
# Display the actual configuration recorded by each completed run.
summary = []
for mode, cfg in configs.items():
    summary.append({"model": mode, "batch_size": cfg["batch_size"],
                    "accumulation": cfg["gradient_accumulation"],
                    "effective_batch": cfg["batch_size"] * cfg["gradient_accumulation"],
                    "head_learning_rate": cfg["learning_rate_heads"],
                    "encoder_learning_rate": cfg.get("learning_rate_encoder", 0),
                    "max_epochs": cfg["max_epochs"], "patience": cfg["patience"],
                    "weight_decay": cfg["weight_decay"], "seed": cfg["seed"],
                    "epochs_completed": completion[mode]["epochs_completed"],
                    "selected_epoch": completion[mode]["best_epoch"]})
display(pd.DataFrame(summary).set_index("model"))


# Notebook cell 29
# FIRST-RUN / EXPLICIT RESUME RECIPE — inactive on Run All.
# Uncomment only after verifying setup, data, selected action and backups.
# # Deliberate opt-in only: do not launch downloads, feature extraction or training on Run All.
# if any([REBUILD_FEATURES, TRAIN_FROZEN, TRAIN_FINETUNED, REPEAT_TEST_INFERENCE]):
#     assert SOURCE_ROOT.is_dir(), "Restore and inspect source and required data/cache artifacts first."
#     sys.path.insert(0, str(SOURCE_ROOT))
#     import run as experiment
#     assert experiment.OUT == OUTPUT_ROOT, "Source output location differs; inspect paths before running."
#     assert experiment.SECRET.is_file(), "The existing limited Drive connection is required for verified backups."
#     if REBUILD_FEATURES:
#         import prepare
#         prepare.main()
#     if TRAIN_FROZEN:
#         experiment.fit("frozen")
#     if TRAIN_FINETUNED:
#         experiment.fit("finetuned")
#     if REPEAT_TEST_INFERENCE:
#         import final_evaluation
#         final_evaluation.main()
# else:
#     print("Rebuild, training and repeated test inference skipped. Saved results are used below.")
print("Expensive launch disabled; reading saved artifacts only.")

# Notebook cell 32
# Restore a complete image-to-logits model without retraining it.
def restore_selected_model(mode, device="cpu"):
    assert mode in ["frozen", "finetuned"]
    path = OUTPUT_ROOT / mode / "best.pt"
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert digest == final_record["checkpoint_hashes"][mode], "Checkpoint differs from the evaluated model."
    import torch
    from transformers import AutoImageProcessor, SiglipVisionModel
    if str(device).startswith("cuda") and torch.cuda.get_device_capability()[0] < 7:
        torch.backends.cudnn.enabled = False
    if str(SOURCE_ROOT) not in sys.path:
        sys.path.insert(0, str(SOURCE_ROOT))
    from inference import ImageClassifier
    from run import PartialSiglip
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    cfg = checkpoint["config"]
    assert cfg["category_order"] == CATEGORIES
    revision = (cfg.get("resolved_base_revision") or cfg["base_extraction_config"].get("model_revision")
                or saved_json("base_revision.json")["resolved_model_revision"])
    model_id = cfg["base_extraction_config"]["model_id"]
    encoder = SiglipVisionModel.from_pretrained(model_id, revision=revision,
                local_files_only=True, attn_implementation="eager")
    heads = torch.nn.Linear(768, 13)
    fine = None
    if mode == "frozen":
        heads.load_state_dict(checkpoint["model_state_dict"])
    else:
        fine = PartialSiglip(encoder, heads)
        fine.load_state_dict(checkpoint["model_state_dict"])
    model = ImageClassifier(encoder, heads, fine).to(device).eval().requires_grad_(False)
    processor = AutoImageProcessor.from_pretrained(model_id, revision=revision, local_files_only=True)
    return model, processor

if LOAD_FULL_MODELS:
    frozen_model, frozen_processor = restore_selected_model("frozen")
    finetuned_model, finetuned_processor = restore_selected_model("finetuned")
    print("Both selected models restored on CPU; no training was performed.")
else:
    print("Model reload helper ready. Set LOAD_FULL_MODELS=True only when image inference is needed.")


# Notebook cell 35
# Plot existing histories; this cell performs no model inference.
import matplotlib.pyplot as plt
fig, axes = plt.subplots(2, 2, figsize=(12, 7), constrained_layout=True)
for column, mode in enumerate(["frozen", "finetuned"]):
    history = pd.DataFrame(saved_json(f"{mode}/history.json"))
    axes[0, column].plot(history.epoch, history.train_loss, label="Training loss")
    axes[0, column].set(title=mode, ylabel="Training objective")
    axes[1, column].plot(history.epoch, history.real_binary_macro_f1, label="Real validation binary macro-F1")
    axes[1, column].plot(history.epoch, history.real_category_macro_f1, label="Real validation category macro-F1")
    if mode == "frozen":
        diagnostic = saved_json("frozen/synthetic_validation_by_epoch.json")
        epochs = sorted(map(int, diagnostic))
        synthetic = [diagnostic[str(epoch)]["binary"]["macro_f1"] for epoch in epochs]
        axes[1, column].plot(epochs, synthetic, linestyle=":", label="Synthetic binary macro-F1 (retrospective)")
    else:
        axes[1, column].plot(history.epoch, history.synthetic_binary_macro_f1, linestyle=":", label="Synthetic validation binary macro-F1")
    for row in range(2):
        axes[row, column].axvline(completion[mode]["best_epoch"], color="gray", linestyle="--", label="Selected epoch")
        axes[row, column].set_xlabel("Epoch")
        axes[row, column].legend(fontsize=8)
plt.show()


# Notebook cell 36
# Compare the selected checkpoint on each validation domain without pooling domains.
validation_rows = []
for mode in ["frozen", "finetuned"]:
    for domain in ["synthetic_validation", "real_validation"]:
        report = saved_json(f"{mode}/{domain}_metrics.json")
        validation_rows.append({"model": mode, "domain": domain,
            "binary_macro_f1": report["binary"]["macro_f1"],
            "category_macro_f1": report["categories_on_true_misleading"]["macro_f1_all_12"],
            "hit_at_1": report["categories_on_true_misleading"]["hit_at_1"]})
display(pd.DataFrame(validation_rows).set_index(["model", "domain"]).round(4))


# Notebook cell 39
# Read measured test reports and verify the expected evaluation population.
test_reports = {mode: saved_json(f"final_test/{mode}_metrics.json") for mode in configs}
for mode, report in test_reports.items():
    assert sum(sum(row) for row in report["binary"]["confusion_matrix"]) == 2077
    assert report["categories_on_true_misleading"]["misleading_images"] == 1441
    print(mode, "checkpoint SHA-256:", final_record["checkpoint_hashes"][mode])


# Notebook cell 42
# Compare both models using identical test examples and metric definitions.
binary_table = pd.DataFrame({mode: report["binary"] for mode, report in test_reports.items()}).T
binary_columns = ["accuracy", "balanced_accuracy", "macro_f1", "positive_precision", "positive_recall", "positive_f1", "roc_auc", "pr_auc_average_precision"]
display(binary_table[binary_columns].astype(float).round(4))
majority_accuracy = 1441 / 2077
print(f"Always-misleading baseline accuracy: {majority_accuracy:.4f}; balanced accuracy: 0.5000")
for mode, report in test_reports.items():
    display(Markdown(f"**{mode} confusion matrix**"))
    display(pd.DataFrame(report["binary"]["confusion_matrix"],
          index=["Actual non-misleading", "Actual misleading"],
          columns=["Predicted non-misleading", "Predicted misleading"]))


# Notebook cell 45
# Report thresholded categories, top-k ranking and category-level support separately.
category_reports = {mode: report["categories_on_true_misleading"] for mode, report in test_reports.items()}
category_columns = ["macro_f1_all_12", "macro_precision_all_12", "macro_recall_all_12", "micro_f1", "subset_accuracy_exact_match", "hit_at_1", "hit_at_2_any_on_exactly_two_labels", "hit_at_2_any_on_at_least_two_labels", "both_correct_at_2_on_exactly_two_labels", "recall_at_2_on_at_least_two_labels"]
display(pd.DataFrame(category_reports).T[category_columns].astype(float).round(4))
per_category = pd.concat({mode: pd.DataFrame(values["per_category"]).set_index("category")
                           for mode, values in category_reports.items()}, names=["model", "category"])
display(per_category[["support", "precision", "recall", "f1", "roc_auc", "average_precision"]].round(4))
for mode, report in test_reports.items():
    print(mode, "whole-pipeline metrics:")
    display(pd.json_normalize({k:v for k,v in report.items() if k not in ["binary", "categories_on_true_misleading"]}).T)


# Notebook cell 57
# Inspect the explicit real-only split artifact; only the split action creates it.
from pathlib import Path
REAL_ONLY_ROOT = Path('/home/jupyter/siglip_runs_20261202/real_only_20261203')
REAL_ONLY_SPLIT = REAL_ONLY_ROOT / 'protocol/team_real_split.csv'
REAL_ONLY_SCRIPT = Path('/home/jupyter/siglip_training/real_only.py')
print('Team real split:', REAL_ONLY_SPLIT)
print('Available:', REAL_ONLY_SPLIT.is_file())
print('Implementation available:', REAL_ONLY_SCRIPT.is_file())
if not REAL_ONLY_SPLIT.is_file():
    print('Run the explicit split action once before preflight and training.')


# Notebook cell 60
# FIRST-RUN / EXPLICIT RESUME RECIPE — inactive on Run All.
# Uncomment only after verifying setup, data, selected action and backups.
# # Deliberate opt-in launcher. Run All only defines and displays the setup.
# START_REAL_ONLY = False
# if START_REAL_ONLY:
#     import subprocess, os
#     assert REAL_ONLY_SCRIPT.is_file()
#     REAL_ONLY_ROOT.mkdir(parents=True, exist_ok=True)
#     python = '/home/jupyter/venvs/siglip-p4/bin/python'
#     # Create the authorized split once, then verify membership before background work.
#     subprocess.run([python, str(REAL_ONLY_SCRIPT), 'split'], check=True)
#     subprocess.run([python, str(REAL_ONLY_SCRIPT), 'preflight'], check=True)
#     pid_path = REAL_ONLY_ROOT / 'pipeline.pid'
#     if pid_path.exists():
#         pid = int(pid_path.read_text())
#         proc = Path(f'/proc/{pid}/stat')
#         assert not (proc.exists() and proc.read_text().split()[2] != 'Z'), 'A pipeline process is already active.'
#     command = ('import subprocess; ' +
#                f'subprocess.run({[python, str(REAL_ONLY_SCRIPT), "prepare"]!r}, check=True); ' +
#                f'subprocess.run({[python, str(REAL_ONLY_SCRIPT), "train"]!r}, check=True)')
#     with (REAL_ONLY_ROOT / 'pipeline.log').open('ab') as log:
#         process = subprocess.Popen([python, '-u', '-c', command], stdout=log, stderr=subprocess.STDOUT,
#                                    stdin=subprocess.DEVNULL, start_new_session=True)
#     pid_path.write_text(str(process.pid))
#     print('Started real-only preparation/training. PID:', process.pid)
# else:
#     print('Real-only launch disabled: existing checkpoints and results remain unchanged.')
print("Expensive launch disabled; reading saved artifacts only.")

# Notebook cell 63
# Read once; do not poll indefinitely or start another run.
import json
for stage in ['head_warmup', 'finetuned_last_two']:
    history_path = REAL_ONLY_ROOT / stage / 'history.json'
    history = json.loads(history_path.read_text()) if history_path.exists() else []
    print(stage, history[-1] if history else 'not started')
    print('Complete:', (REAL_ONLY_ROOT / stage / 'COMPLETE.json').is_file())
log_path = REAL_ONLY_ROOT / 'pipeline.log'
if log_path.is_file():
    print('\nRecent pipeline messages:')
    print('\n'.join(log_path.read_text(errors='replace').splitlines()[-12:]))


# Notebook cell 66
# Display saved real-only reports when available; do not run test inference here.
reports_dir = REAL_ONLY_ROOT / 'final_test'
paths = sorted(reports_dir.glob('*_metrics.json')) if reports_dir.exists() else []
if paths:
    import pandas as pd
    rows = []
    for path in paths:
        metrics = json.loads(path.read_text())
        rows.append(dict(checkpoint=path.stem.replace('_metrics',''), **metrics['binary']))
    display(pd.DataFrame(rows).drop(columns=['confusion_matrix','per_class']).set_index('checkpoint'))
    for path in paths:
        metrics = json.loads(path.read_text())
        print(path.stem, 'conditional category and pipeline metrics:')
        display(pd.json_normalize({k:v for k,v in metrics.items() if k != 'binary'}).T)
else:
    print('No completed real-only test reports yet; no performance is claimed.')


# Notebook cell 70
# Locate existing protocol files; this cell does not prepare data or train.
from pathlib import Path
import json
SEQUENTIAL_ROOT = Path('/home/jupyter/siglip_runs_20261202/sequential_10k_real_20261203')
SEQUENTIAL_SCRIPT = Path('/home/jupyter/siglip_training/sequential.py')
SEQUENTIAL_PACKAGE = Path('/home/jupyter/siglip_training/sequential_protocol')
SEQUENTIAL_PYTHON = '/home/jupyter/venvs/siglip-p4/bin/python'
print('Implementation available:', SEQUENTIAL_SCRIPT.is_file())
print('Shared synthetic manifest:', SEQUENTIAL_PACKAGE / 'manifests/synthetic_train_10k.jsonl')
print('Run and shared-backup subfolder:', SEQUENTIAL_ROOT.name)


# Notebook cell 72
# Read saved settings when present, without importing a model into GPU memory.
config_path = SEQUENTIAL_ROOT / 'config.json'
if config_path.is_file():
    display(json.loads(config_path.read_text()))
else:
    print('Configuration will be saved and verified during explicit preflight.')


# Notebook cell 74
# FIRST-RUN / EXPLICIT RESUME RECIPE — inactive on Run All.
# Uncomment only after verifying setup, data, selected action and backups.
# # Explicit opt-in only: normal Run All never starts or repeats expensive work.
# START_SEQUENTIAL = False
# if START_SEQUENTIAL:
#     import os, subprocess
#     assert SEQUENTIAL_SCRIPT.is_file()
#     SEQUENTIAL_ROOT.mkdir(parents=True, exist_ok=True)
#     pid_file = SEQUENTIAL_ROOT / 'pipeline.pid'
#     if pid_file.exists():
#         pid = int(pid_file.read_text())
#         proc = Path(f'/proc/{pid}/stat')
#         assert not (proc.exists() and proc.read_text().split()[2] != 'Z'), 'Pipeline already running.'
#     with (SEQUENTIAL_ROOT / 'pipeline.log').open('ab') as log:
#         process = subprocess.Popen(
#             [SEQUENTIAL_PYTHON, '-u', str(SEQUENTIAL_SCRIPT), 'pipeline'],
#             stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
#             start_new_session=True,
#         )
#     pid_file.write_text(str(process.pid))
#     print('Started/resumed sequential pipeline. PID:', process.pid)
# else:
#     print('Launch disabled. Existing training can still be running in the background; check Section 23.')
print("Expensive launch disabled; reading saved artifacts only.")

# Notebook cell 76
# One status read: no polling loop, model loading or training.
import json
for stage in ['synthetic_head_warmup', 'synthetic_adaptation', 'real_adaptation']:
    history_path = SEQUENTIAL_ROOT / stage / 'history.json'
    history = json.loads(history_path.read_text()) if history_path.is_file() else []
    print(stage, history[-1] if history else 'not started')
    print('Complete:', (SEQUENTIAL_ROOT / stage / 'COMPLETE.json').is_file())
log_path = SEQUENTIAL_ROOT / 'pipeline.log'
if log_path.is_file():
    print('Recent pipeline log:')
    print('\n'.join(log_path.read_text(errors='replace').splitlines()[-15:]))
print('Final testing complete:', (SEQUENTIAL_ROOT / 'final_test/COMPLETE.json').is_file())


# Notebook cell 78
# Show saved final metrics; no inference is repeated by this cell.
import pandas as pd
paths = sorted((SEQUENTIAL_ROOT / 'final_test').glob('*_metrics.json'))
if not paths:
    print('No completed sequential test reports yet; no performance claimed.')
else:
    rows = []
    for path in paths:
        report = json.loads(path.read_text())
        rows.append(dict(checkpoint=path.stem, **{
            key: value for key, value in report['binary'].items()
            if key not in ['confusion_matrix', 'per_class']
        }))
        print(path.stem, 'category and whole-pipeline reports:')
        display(pd.json_normalize({key: value for key, value in report.items() if key != 'binary'}).T)
    display(pd.DataFrame(rows).set_index('checkpoint'))


# Notebook cell 83
# Read actual configurations without creating models or running inference.
import json, io
from pathlib import Path
import pandas as pd
from IPython.display import display, Markdown, HTML

def completed_report(relative):
    path = OUTPUT_ROOT / relative
    if path.is_file():
        return json.loads(path.read_text())
    print("Using embedded report snapshot:", relative)
    return REPORT_SNAPSHOTS[relative]

for study in ["real_only_20261203", "sequential_10k_real_20261203"]:
    key=study+"/config.json"
    if key in REPORT_SNAPSHOTS:
        display(Markdown("### Recorded configuration: "+study))
        display(pd.json_normalize(completed_report(key)).T.rename(columns={0:"saved value"}))


# Notebook cell 85
# Load each saved report; no model inference or test-time selection is performed.
metric_reports={}
for study in ["real_only_20261203","sequential_10k_real_20261203"]:
    for key in sorted(REPORT_SNAPSHOTS):
        if key.startswith(study+"/final_test/") and key.endswith("_metrics.json"):
            metric_reports[key]=completed_report(key)
            display(Markdown("### "+key.split("/")[-1]))
            flat=pd.json_normalize(metric_reports[key]).T
            flat.columns=["saved value"]
            display(flat)
rows=[]
for key,report in metric_reports.items():
    scalars={k:v for k,v in pd.json_normalize(report).iloc[0].to_dict().items() if isinstance(v,(int,float)) and not isinstance(v,bool)}
    rows.append({"checkpoint":key, **scalars})
display(pd.DataFrame(rows).set_index("checkpoint"))


# Notebook cell 87
# Read saved per-category results, falling back to the embedded identical snapshot.
analysis_dir=OUTPUT_ROOT/"sequential_10k_real_20261203"/"analysis_20261204"
metrics_path=analysis_dir/"category_metrics.csv"
category_details=pd.read_csv(metrics_path if metrics_path.exists() else io.StringIO(CATEGORY_METRICS_CSV))
assert set(category_details.model)=={"real_binary","real_categories","sequential_binary","sequential_categories"}
for name,frame in category_details.groupby("model",sort=False):
    display(Markdown("### "+name))
    display(frame.set_index("category").round(4))
comparison=category_details.pivot(index="category",columns="model",values="f1")
display(Markdown("### Per-category F1 comparison"))
display(comparison.round(4))


# Notebook cell 89
# CPU-only plot from saved numbers; normally a few seconds.
import matplotlib.pyplot as plt
ax=comparison.plot.barh(figsize=(11,8),xlim=(0,1),title="Category F1 on the same real test images")
ax.set_xlabel("F1 at threshold 0.5; conditional on true misleading images")
ax.set_ylabel("")
ax.legend(title="Validation-selected checkpoint",bbox_to_anchor=(1.02,1),loc="upper left")
plt.tight_layout(); plt.show()


# Notebook cell 91
# Show ranking diagnostics and paired comparisons with recorded denominators.
summary_path=analysis_dir/"summary.json"
analysis_summary=json.loads(summary_path.read_text()) if summary_path.exists() else CATEGORY_ANALYSIS
ranking=[]
for name,values in analysis_summary["models"].items():
    ranking.append({"model":name, **{k:v for k,v in values.items() if isinstance(v,(int,float))}})
display(pd.DataFrame(ranking).set_index("model").round(4))
display(pd.json_normalize(analysis_summary["paired_hit1"]).T.rename(columns={0:"saved comparison"}))


# Notebook cell 93
# Confusions and limitations are read from the saved analysis; no image inference.
for name,details in analysis_summary["models"].items():
    display(Markdown("### Top-one confusions: "+name))
    display(pd.DataFrame(details.get("single_label_confusions",[])))
for item in analysis_summary["limitations"]:
    display(Markdown("- "+item))


# Notebook cell 96
# Display the live report or its embedded copy, isolated from notebook styling.
import base64, html
report_path=analysis_dir/"report.html"
html_report=report_path.read_text() if report_path.exists() else base64.b64decode(ILLUSTRATED_REPORT_B64).decode()
iframe='<iframe title="Complete category analysis" style="width:100%;height:1600px;border:1px solid #ddd" srcdoc="'+html.escape(html_report,quote=True)+'"></iframe>'
display(HTML(iframe))

