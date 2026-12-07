"""Experiment settings, model presets and GPU detection.

An ``ExperimentConfig`` says *what* to train (model, recipe, split, seed...).
Training settings left as ``None`` (epochs, learning rates, batch size...)
are filled from ``MODEL_PRESETS``: the recipe that gave the reference
results for each model. ``ExperimentConfig.resolve()`` returns the final
values; they are saved in ``config.json`` next to the settings.

``GpuProfile`` describes the machine (GPU name, memory, compute capability)
and decides the numeric precision: bfloat16 on GPUs that support it (L4,
A100), float32 elsewhere (the Tesla P4 has no bfloat16).
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

MODELS = ("cnn", "efficientnet_b0", "siglip_base", "siglip_so400m")
RECIPES = ("real", "synth_only", "synth_then_real", "mix")
SPLITS = (
    "official",
    "track1",
    "track2",
    "team_official",
    "team_1708",
    "curve_1026",
    "curve_1526",
    "curve_2077",
)
LABEL_VERSIONS = ("v1", "v2", "v3")
PRECISIONS = ("auto", "fp32", "bf16", "fp16")


@dataclass(frozen=True)
class ModelPreset:
    """The training recipe of one model family.

    Attributes:
        image_size: Input size in pixels (square).
        batch_size: Charts per optimizer micro-batch.
        accumulation: Micro-batches per optimizer step (effective batch =
            batch_size * accumulation).
        epochs: Maximum epochs on the real (or mixed) training charts.
        encoder_lr: Learning rate of the pretrained/backbone weights.
        head_lr: Learning rate of the two output heads.
        synthetic_epochs: Maximum epochs of a synthetic training stage.
        synthetic_encoder_lr: Backbone learning rate on synthetic charts.
        synthetic_head_lr: Head learning rate on synthetic charts.
        warmup_epochs: Epochs that train only the heads before the backbone
            (0 = no warm-up stage).
        warmup_lr: Head learning rate during the warm-up.
        trainable_blocks: SigLIP only: how many of the last transformer
            blocks are trained (the others stay frozen).
        patience: Early stopping: epochs without improvement of the
            validation binary macro-F1 before stopping.
        dropout: Dropout before the heads.
        min_gpu_memory_gb: Smallest GPU memory the model fits in.
        hf_id: Hugging Face model id (SigLIP only).
        revision: Pinned Hugging Face commit, so results are reproducible.
    """

    image_size: int
    batch_size: int
    accumulation: int
    epochs: int
    encoder_lr: float
    head_lr: float
    synthetic_epochs: int
    synthetic_encoder_lr: float
    synthetic_head_lr: float
    warmup_epochs: int
    warmup_lr: float
    trainable_blocks: int | None
    patience: int
    dropout: float
    min_gpu_memory_gb: float
    hf_id: str | None = None
    revision: str | None = None


MODEL_PRESETS: dict[str, ModelPreset] = {
    # Small CNN from random weights: needs many epochs and a high learning rate.
    "cnn": ModelPreset(
        image_size=224, batch_size=32, accumulation=1, epochs=25,
        encoder_lr=1e-3, head_lr=1e-3, synthetic_epochs=8,
        synthetic_encoder_lr=1e-3, synthetic_head_lr=1e-3,
        warmup_epochs=0, warmup_lr=1e-3, trainable_blocks=None,
        patience=8, dropout=0.3, min_gpu_memory_gb=2,
    ),
    # torchvision EfficientNet-B0, ImageNet weights, fine-tuned end to end
    # (the same settings as the Keras reference: lr 1e-4, 8 epochs).
    "efficientnet_b0": ModelPreset(
        image_size=224, batch_size=32, accumulation=1, epochs=8,
        encoder_lr=1e-4, head_lr=1e-4, synthetic_epochs=3,
        synthetic_encoder_lr=3e-4, synthetic_head_lr=3e-4,
        warmup_epochs=0, warmup_lr=1e-3, trainable_blocks=None,
        patience=4, dropout=0.2, min_gpu_memory_gb=4,
    ),
    # The team's SigLIP recipe: last 2 of 12 blocks trained, heads warmed up
    # first, small learning rates, up to 50 epochs with patience 20.
    "siglip_base": ModelPreset(
        image_size=384, batch_size=8, accumulation=4, epochs=50,
        encoder_lr=5e-6, head_lr=5e-5, synthetic_epochs=10,
        synthetic_encoder_lr=5e-6, synthetic_head_lr=5e-5,
        warmup_epochs=10, warmup_lr=1e-3, trainable_blocks=2,
        patience=20, dropout=0.1, min_gpu_memory_gb=6,
        hf_id="google/siglip-base-patch16-384",
        revision="41aec1c83b32e0a6fca20ad88ba058aa5b5ea394",
    ),
    # The supervisor's reference (Keras so400m): last 6 of 27 blocks, lr 5e-5,
    # batch 8, 4 epochs, bfloat16. Needs a 24 GB GPU (NVIDIA L4 or A100).
    "siglip_so400m": ModelPreset(
        image_size=384, batch_size=8, accumulation=1, epochs=4,
        encoder_lr=5e-5, head_lr=5e-5, synthetic_epochs=2,
        synthetic_encoder_lr=5e-5, synthetic_head_lr=5e-5,
        warmup_epochs=0, warmup_lr=1e-3, trainable_blocks=6,
        patience=4, dropout=0.1, min_gpu_memory_gb=20,
        hf_id="google/siglip-so400m-patch14-384",
        revision="9fdffc58afc957d1a03a25b10dba0329ab15c2a3",
    ),
}

# Rough training speed in charts per second, used only to print a time
# estimate before a grid starts. Measured loosely; treat as an order of size.
ROUGH_CHARTS_PER_SECOND: dict[str, dict[str, float]] = {
    "cnn": {"P4": 300, "T4": 500, "L4": 800, "A100": 2000, "other": 400, "cpu": 20},
    "efficientnet_b0": {"P4": 120, "T4": 220, "L4": 380, "A100": 1000, "other": 200, "cpu": 6},
    "siglip_base": {"P4": 12, "T4": 30, "L4": 60, "A100": 150, "other": 30, "cpu": 1},
    "siglip_so400m": {"P4": 0, "T4": 0, "L4": 15, "A100": 50, "other": 10, "cpu": 0.2},
}


@dataclass(frozen=True)
class ResolvedSettings:
    """The concrete training values of one experiment (preset + overrides)."""

    image_size: int
    batch_size: int
    accumulation: int
    epochs: int
    encoder_lr: float
    head_lr: float
    synthetic_epochs: int
    synthetic_encoder_lr: float
    synthetic_head_lr: float
    warmup_epochs: int
    warmup_lr: float
    trainable_blocks: int | None
    patience: int
    dropout: float
    num_workers: int


@dataclass
class ExperimentConfig:
    """Everything that defines one experiment.

    Attributes:
        model: One of ``MODELS``.
        recipe: ``real`` (real charts only), ``synth_only`` (synthetic charts
            only, the paper's protocol), ``synth_then_real`` (synthetic stage,
            then real stage) or ``mix`` (real + synthetic in one stage).
        split: Which real charts train / validate / test (see
            ``data/splits.py``).
        synthetic_pool: Which synthetic charts: ``sample_11997``,
            ``all_46164`` or ``manifest:<path.jsonl>``.
        mix_ratio: For ``mix``: synthetic charts per real training chart
            (0.25, 1, 4 ...).
        seed: Random seed (data order, augmentation, head initialisation).
        label_version: ``v1`` (original labels), ``v2`` / ``v3`` (curated
            training labels; test labels never change).
        epochs, synthetic_epochs, warmup_epochs, encoder_lr, head_lr,
            synthetic_encoder_lr, synthetic_head_lr, batch_size,
            accumulation, image_size, trainable_blocks, patience:
            ``None`` = the model preset's value.
        weight_decay: AdamW weight decay.
        grad_clip: Maximum gradient norm.
        lr_patience: Epochs without improvement before the learning rate
            is halved (ReduceLROnPlateau).
        lr_factor: Learning-rate reduction factor.
        category_pos_weight: Weight rare issues more in the category loss
            (sqrt(negatives / positives), clipped to [1, 5]).
        prefix_cache: SigLIP only: store the frozen blocks' output once
            (float16 on disk) instead of recomputing it every epoch.
        pretrained: Start from pretrained weights (tests use ``False``).
        precision: ``auto``, ``fp32``, ``bf16`` or ``fp16``.
        num_workers: DataLoader worker processes (``None`` = 4 on GPU,
            0 on CPU).
        validation_fold: Which grouped fold of the training charts
            validates (tracks and curve splits).
        selection: Which weights a stage keeps: ``best`` (the epoch with
            the best validation binary macro-F1, with early stopping and a
            learning rate that halves on a plateau: the team's protocol) or
            ``last`` (every epoch runs at a constant learning rate and the
            final weights are kept: the Keras reference protocol).
        train_on_validation: Also train on the validation charts (the
            Keras reference trained on all 2,077 track 2 charts). The
            validation scores are then optimistic and only logged; use it
            with ``selection="last"``.
        data_root: Folder with the Arrow datasets (``real/``,
            ``synth_13855/``, ``synth_all/``).
        runs_root: Folder that receives one sub-folder per run.
        cache_root: Folder for the SigLIP prefix cache (``None`` =
            ``<runs_root>/_cache``).
        team_split_csv: The team's ``team_real_split.csv`` (split
            ``team_1708``).
        synthetic_metadata: ``misviz_synth.json``, needed to map a
            ``manifest:`` pool's image paths to charts.
        smoke: Tiny run (a few charts, 1 epoch) to test the code on a CPU.
        smoke_charts: Charts per part in a smoke run.
        name: Optional run name instead of the automatic one.
    """

    model: str = "efficientnet_b0"
    recipe: str = "real"
    split: str = "track2"
    synthetic_pool: str = "sample_11997"
    mix_ratio: float = 1.0
    seed: int = 42
    label_version: str = "v1"
    epochs: int | None = None
    synthetic_epochs: int | None = None
    warmup_epochs: int | None = None
    encoder_lr: float | None = None
    head_lr: float | None = None
    synthetic_encoder_lr: float | None = None
    synthetic_head_lr: float | None = None
    batch_size: int | None = None
    accumulation: int | None = None
    image_size: int | None = None
    trainable_blocks: int | None = None
    patience: int | None = None
    weight_decay: float = 1e-4
    grad_clip: float = 1.0
    lr_patience: int = 5
    lr_factor: float = 0.5
    category_pos_weight: bool = False
    prefix_cache: bool = True
    pretrained: bool = True
    precision: str = "auto"
    num_workers: int | None = None
    validation_fold: int = 0
    selection: str = "best"
    train_on_validation: bool = False
    data_root: str = "data/arrow"
    runs_root: str = "runs"
    cache_root: str | None = None
    team_split_csv: str | None = None
    synthetic_metadata: str | None = None
    smoke: bool = False
    smoke_charts: int = 24
    name: str | None = None

    # Fields that change where files are, not what is learned: they are
    # left out of the config hash so a run can move between machines. The
    # *contents* of the input files (split CSV, manifest, metadata) are
    # hashed instead: see ``input_digests``.
    _NOT_HASHED = ("data_root", "runs_root", "cache_root", "num_workers", "name",
                   "team_split_csv", "synthetic_metadata")

    def __post_init__(self) -> None:
        """Validate the settings as soon as the config is created."""
        self.validate()
        # Digests of the input files, read once per config (see input_digests).
        self._digests: tuple[tuple[tuple[str, str], ...], dict[str, str]] | None = None

    def validate(self) -> None:
        """Raise ``ValueError`` with a clear message for an invalid setting."""
        if self.model not in MODELS:
            raise ValueError(f"model must be one of {MODELS}, got {self.model!r}")
        if self.recipe not in RECIPES:
            raise ValueError(f"recipe must be one of {RECIPES}, got {self.recipe!r}")
        if self.split not in SPLITS:
            raise ValueError(f"split must be one of {SPLITS}, got {self.split!r}")
        if self.selection not in ("best", "last"):
            raise ValueError(f"selection must be 'best' or 'last', got {self.selection!r}")
        if self.train_on_validation and self.selection != "last":
            # Picking an epoch on charts the model trained on would reward overfitting.
            raise ValueError("train_on_validation needs selection='last'")
        if self.label_version not in LABEL_VERSIONS:
            raise ValueError(f"label_version must be one of {LABEL_VERSIONS}")
        if self.precision not in PRECISIONS:
            raise ValueError(f"precision must be one of {PRECISIONS}")
        if self.recipe == "mix" and self.mix_ratio <= 0:
            raise ValueError("mix_ratio must be > 0 for the mix recipe")
        pool_ok = self.synthetic_pool in ("sample_11997", "all_46164") or (
            self.synthetic_pool.startswith("manifest:")
        )
        if not pool_ok:
            raise ValueError(
                "synthetic_pool must be sample_11997, all_46164 or manifest:<path.jsonl>"
            )
        if self.split == "team_1708" and not self.team_split_csv:
            raise ValueError("split team_1708 needs team_split_csv (protocol/team_real_split.csv)")

    @property
    def preset(self) -> ModelPreset:
        """The model's preset."""
        return MODEL_PRESETS[self.model]

    @property
    def uses_synthetic(self) -> bool:
        """Whether the recipe trains on synthetic charts."""
        return self.recipe != "real"

    @property
    def selection_rule(self) -> str:
        """The checkpoint rule, as recorded in exports.

        ``binary_macro_f1``: the epoch with the best validation binary
        macro-F1 (the team's name for it); ``last_epoch``: the final weights.
        """
        return "last_epoch" if self.selection == "last" else "binary_macro_f1"

    def input_files(self) -> dict[str, str]:
        """The files that decide which charts this run uses, by role.

        Only the files the run really reads: the split CSV for
        ``team_1708``, the manifest (and the metadata that maps its image
        paths) for a ``manifest:`` pool of a recipe with synthetic charts.
        """
        files = {}
        if self.split == "team_1708" and self.team_split_csv:
            files["team_split_csv"] = self.team_split_csv
        if self.uses_synthetic and self.synthetic_pool.startswith("manifest:"):
            files["synthetic_manifest"] = self.synthetic_pool.split(":", 1)[1]
            if self.synthetic_metadata:
                files["synthetic_metadata"] = self.synthetic_metadata
        return files

    def input_digests(self) -> dict[str, str]:
        """SHA-256 of each input file's contents, by role.

        A path says where a file is, not what it contains: two split files
        at the same path that exchange train and test charts must give two
        different runs. Read once per config object.

        Raises:
            FileNotFoundError: An input file is missing (its contents
                identify the run, so the run cannot be named without it).
        """
        files = tuple(sorted(self.input_files().items()))
        if self._digests is None or self._digests[0] != files:
            digests = {}
            for role, path in files:
                if not Path(path).is_file():
                    raise FileNotFoundError(f"{role} {path} not found: its contents identify the run")
                digests[role] = file_sha256(path)
            self._digests = (files, digests)
        return dict(self._digests[1])

    def resolve(self, on_gpu: bool = True) -> ResolvedSettings:
        """Fill every ``None`` setting from the model preset.

        Args:
            on_gpu: Used to choose the default number of DataLoader workers.

        Returns:
            The concrete settings. A smoke run keeps 1 epoch per stage.
        """
        preset = self.preset

        def pick(name: str) -> Any:
            # The config value wins; None means "use the preset".
            value = getattr(self, name)
            return getattr(preset, name) if value is None else value

        epochs, synthetic_epochs, warmup_epochs = (
            pick("epochs"), pick("synthetic_epochs"), pick("warmup_epochs")
        )
        if self.smoke:
            # A smoke run only checks that every code path works.
            epochs, synthetic_epochs = 1, 1
            warmup_epochs = min(warmup_epochs, 1)
        workers = self.num_workers if self.num_workers is not None else (4 if on_gpu else 0)
        return ResolvedSettings(
            image_size=pick("image_size"),
            batch_size=pick("batch_size"),
            accumulation=pick("accumulation"),
            epochs=epochs,
            encoder_lr=pick("encoder_lr"),
            head_lr=pick("head_lr"),
            synthetic_epochs=synthetic_epochs,
            synthetic_encoder_lr=pick("synthetic_encoder_lr"),
            synthetic_head_lr=pick("synthetic_head_lr"),
            warmup_epochs=warmup_epochs,
            warmup_lr=preset.warmup_lr,
            trainable_blocks=pick("trainable_blocks"),
            patience=pick("patience"),
            dropout=preset.dropout,
            num_workers=workers,
        )

    def to_dict(self) -> dict[str, Any]:
        """All settings as a plain dict (JSON-ready)."""
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> ExperimentConfig:
        """Build a config from a dict, ignoring unknown keys (newer files)."""
        known = {f.name for f in dataclasses.fields(cls)}
        return cls(**{k: v for k, v in values.items() if k in known})

    def to_json(self, path: str | Path) -> None:
        """Write the config (and its resolved values) atomically."""
        payload = {
            "config": self.to_dict(),
            "resolved": dataclasses.asdict(self.resolve()),
            "input_digests": self.input_digests(),
            "config_hash": self.config_hash,
            "run_name": self.run_name,
        }
        write_json_atomic(path, payload)

    @classmethod
    def from_json(cls, path: str | Path) -> ExperimentConfig:
        """Read a config written by ``to_json`` (or a plain settings dict)."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(data.get("config", data))

    @property
    def config_hash(self) -> str:
        """Short hash of the settings that change the result.

        Input files count by their contents, never by their paths (a config
        without input files hashes exactly as before they were added).
        """
        values = {k: v for k, v in self.to_dict().items() if k not in self._NOT_HASHED}
        if values["synthetic_pool"].startswith("manifest:"):
            values["synthetic_pool"] = "manifest"
        digests = self.input_digests()
        if digests:
            values["input_digests"] = digests
        text = json.dumps(values, sort_keys=True)
        return hashlib.sha256(text.encode("utf-8")).hexdigest()[:10]

    @property
    def run_name(self) -> str:
        """Readable, unique folder name, e.g. ``siglip_base_track2_real_s42``.

        Settings that differ from the defaults (other learning rates,
        epochs...) add a short hash so two different runs never share a
        folder.
        """
        if self.name:
            return self.name
        recipe = self.recipe
        if self.recipe == "mix":
            recipe += f"{self.mix_ratio:g}"
        parts = [self.model, self.split, recipe]
        if self.uses_synthetic and self.synthetic_pool != "sample_11997":
            pool = self.synthetic_pool
            if pool.startswith("manifest:"):
                pool = "manifest-" + Path(pool.split(":", 1)[1]).stem
            parts.append(pool)
        if self.label_version != "v1":
            parts.append(f"labels-{self.label_version}")
        if self.selection == "last":
            # The reference protocol: "last" (final weights), "trainval" when
            # the validation charts trained too.
            parts.append("trainval" if self.train_on_validation else "last")
        parts.append(f"s{self.seed}")
        digests = self.input_digests()
        if digests:
            # Which split / manifest contents: another file, another folder.
            text = json.dumps(digests, sort_keys=True)
            parts.append("d" + hashlib.sha256(text.encode("utf-8")).hexdigest()[:6])
        # Any other setting changed from its default: add the hash.
        defaults = ExperimentConfig(
            model=self.model, recipe=self.recipe, split=self.split,
            synthetic_pool=self.synthetic_pool, mix_ratio=self.mix_ratio,
            seed=self.seed, label_version=self.label_version,
            team_split_csv=self.team_split_csv, synthetic_metadata=self.synthetic_metadata,
            smoke=self.smoke, selection=self.selection, train_on_validation=self.train_on_validation,
        )
        if defaults.config_hash != self.config_hash:
            parts.append(f"h{self.config_hash[:6]}")
        if self.smoke:
            parts.append("smoke")
        return "_".join(parts)


@dataclass(frozen=True)
class GpuProfile:
    """The machine a run happens on.

    Attributes:
        name: GPU name (``"cpu"`` without a GPU).
        memory_gb: GPU memory in GB (0 on CPU).
        capability: CUDA compute capability, e.g. ``(6, 1)`` for a Tesla
            P4, ``(8, 9)`` for an L4.
    """

    name: str = "cpu"
    memory_gb: float = 0.0
    capability: tuple[int, int] = (0, 0)

    @classmethod
    def detect(cls) -> GpuProfile:
        """Read the first CUDA GPU's properties (or describe the CPU)."""
        import torch

        if not torch.cuda.is_available():
            return cls()
        props = torch.cuda.get_device_properties(0)
        return cls(
            name=props.name,
            memory_gb=round(props.total_memory / 1024**3, 1),
            capability=(props.major, props.minor),
        )

    @property
    def is_gpu(self) -> bool:
        """True when a CUDA GPU is present."""
        return self.name != "cpu"

    @property
    def device(self) -> str:
        """The torch device string."""
        return "cuda" if self.is_gpu else "cpu"

    @property
    def gpu_class(self) -> str:
        """A short family name used by the time estimates."""
        if not self.is_gpu:
            return "cpu"
        for family in ("P4", "T4", "L4", "A100"):
            if family in self.name:
                return family
        return "other"

    @property
    def supports_bf16(self) -> bool:
        """bfloat16 needs compute capability 8.0 or newer (A100, L4)."""
        return self.is_gpu and self.capability >= (8, 0)

    def precision(self, requested: str = "auto") -> str:
        """Choose the numeric precision.

        Args:
            requested: ``auto`` picks bf16 when supported, else fp32.

        Returns:
            ``fp32``, ``bf16`` or ``fp16``.

        Raises:
            ValueError: bf16/fp16 asked for on hardware that cannot use it.
        """
        if requested == "auto":
            return "bf16" if self.supports_bf16 else "fp32"
        if requested == "bf16" and not self.supports_bf16:
            raise ValueError(f"{self.name} has no bfloat16 support: use --precision fp32")
        if requested == "fp16" and not self.is_gpu:
            raise ValueError("fp16 needs a GPU")
        return requested

    def check(self, config: ExperimentConfig) -> None:
        """Refuse runs this machine cannot do, with a clear message.

        Raises:
            RuntimeError: No GPU for a full run, or too little GPU memory.
        """
        if not self.is_gpu and not config.smoke:
            raise RuntimeError(
                "No CUDA GPU found. A full run on a CPU would take days: "
                "use --smoke to test the code, or run on the Workbench GPU VM."
            )
        needed = MODEL_PRESETS[config.model].min_gpu_memory_gb
        if self.is_gpu and self.memory_gb < needed:
            raise RuntimeError(
                f"{config.model} needs at least {needed:g} GB of GPU memory; "
                f"this {self.name} has {self.memory_gb:g} GB. Create a "
                "g2-standard-8 Workbench VM (NVIDIA L4, 24 GB) or use an A100."
            )

    def apply_backend_flags(self) -> None:
        """Set PyTorch backend flags for this GPU.

        The Tesla P4 (compute capability 6.1) crashed with cuDNN in the
        team's notebooks, so cuDNN is switched off there, as they did.
        """
        import torch

        if self.capability == (6, 1) or "P4" in self.name:
            torch.backends.cudnn.enabled = False
            logger.info("Tesla P4: cuDNN disabled (as in the team's working notebook)")
        if self.capability >= (8, 0):
            # TF32 matrix products: faster on Ampere+ with negligible effect.
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

    def describe(self) -> str:
        """One line for the logs."""
        if not self.is_gpu:
            return "CPU only"
        major, minor = self.capability
        return f"{self.name} ({self.memory_gb:g} GB, compute capability {major}.{minor})"


def file_sha256(path: str | Path) -> str:
    """SHA-256 of a file's bytes (read in 1 MB pieces)."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for piece in iter(lambda: handle.read(1 << 20), b""):
            digest.update(piece)
    return digest.hexdigest()


def write_json_atomic(path: str | Path, data: Any) -> None:
    """Write JSON to ``<path>.part`` and then move it into place.

    A reader never sees a half-written file: the rename is atomic.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".part")
    partial.write_text(json.dumps(data, indent=2, default=_json_default), encoding="utf-8")
    partial.replace(path)


def _json_default(value: Any) -> Any:
    """Convert numpy scalars/arrays and paths for ``json.dumps``."""
    if hasattr(value, "tolist"):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Not JSON serialisable: {type(value).__name__}")
