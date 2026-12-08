"""Training histories of the nine models, brought to the same columns.

Each family logged its own column names; here every phase becomes a table with
`epoch` (1 = after the first training epoch, 0 = the evaluation before
training, which only EfficientNet logged), `train_loss`, `val_binary_macro_f1`
and `val_category_macro_f1` (conditional on misleading images), plus the
validation domain and the phase's selected epoch.
"""
from __future__ import annotations

import pandas as pd

from .registry import MODELS, fetch

# family -> {our column: their column}
_COLUMNS = {
    "cnn_keras": {"train_loss": "loss", "val_binary_macro_f1": "val_binary_macro_f1",
                  "val_category_macro_f1": "val_category_macro_f1"},
    "cnn_custom": {"train_loss": "training_loss", "val_binary_macro_f1": "val_binary_macro_f1",
                   "val_category_macro_f1": "val_conditional_category_macro_f1"},
    "efficientnet": {"val_binary_macro_f1": "val_binary_macro_f1",
                     "val_category_macro_f1": "val_category_macro_f1_conditional"},
    "siglip": {"train_loss": "train_loss", "val_binary_macro_f1": "binary_macro_f1",
               "val_category_macro_f1": "category_macro_f1"},
}


def phase_table(model, phase) -> pd.DataFrame:
    raw = pd.read_csv(fetch(phase.history))
    raw = raw.loc[:, ~raw.columns.str.startswith("Unnamed")]
    if model.family == "cnn":
        kind = "cnn_custom" if "training_loss" in raw.columns else "cnn_keras"
        epoch = raw["epoch"] + (1 if kind == "cnn_keras" else 0)   # Keras CSVLogger counts from 0
    elif model.family == "efficientnet":
        kind = "efficientnet"
        epoch = raw["epoch"]                                        # 0 = before training
    else:
        kind = "siglip"
        epoch = raw["epoch"]
    table = pd.DataFrame({"epoch": epoch.astype(int)})
    for ours, theirs in _COLUMNS[kind].items():
        table[ours] = raw[theirs]
    if kind == "efficientnet":
        table["train_loss"] = raw["train_binary_bce"] + raw["train_category_bce_conditional"]
    table["phase"] = phase.name
    table["validation"] = phase.validation
    table["selected"] = table["epoch"] == phase.selected_epoch if phase.selected_epoch is not None else False
    return table[["phase", "validation", "epoch", "train_loss", "val_binary_macro_f1",
                  "val_category_macro_f1", "selected"]]


def history(key: str) -> pd.DataFrame:
    """All phases of one model, one after the other, with a running `step` (epochs so far)."""
    model = MODELS[key]
    parts, offset = [], 0
    for phase in model.phases:
        table = phase_table(model, phase)
        # a later phase's epoch 0 (EfficientNet's evaluation before training) goes after the previous phase
        table["step"] = table["epoch"] + offset + (1 if offset and table["epoch"].min() == 0 else 0)
        offset = int(table["step"].max())
        parts.append(table)
    return pd.concat(parts, ignore_index=True)
