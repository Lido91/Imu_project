#!/usr/bin/env python3
"""Raw APDM IMU deep-learning baseline for patient-vs-normal classification.

This uses extracted raw HDF5 time series stored as NumPy arrays. Each trial
becomes a fixed-length multichannel sequence:

  6 sensor locations x (accelerometer xyz + gyroscope xyz) = 36 channels

The model can be a small CNN, LSTM, or ResNet1D evaluated with grouped
subject-level cross-validation.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import os
import random
import tempfile
import warnings
from dataclasses import dataclass
from pathlib import Path

import h5py

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "matplotlib"))
os.environ.setdefault("LIGHTNING_DISABLE_TIPS", "1")
warnings.filterwarnings(
    "ignore",
    message=".*does not have many workers.*",
    category=UserWarning,
)

import lightning.pytorch as pl
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_TRIAL_INDEX = SCRIPT_DIR / "trial_index_all_extracted.csv"
DEFAULT_ARRAY_DIR = SCRIPT_DIR / "raw_imu_arrays_all_extracted_512"
DEFAULT_OUTPUT_DIR = SCRIPT_DIR / "raw_imu_deep_results_all_extracted_5fold"
DEFAULT_CACHE_PATH = SCRIPT_DIR / "raw_imu_deep_cache_all_extracted_512.npz"

SENSOR_ORDER = [
    "LEFT_FOOT",
    "RIGHT_FOOT",
    "LUMBAR",
    "STERNUM",
    "LEFT_WRIST",
    "RIGHT_WRIST",
]
SIGNAL_NAMES = ["Accelerometer", "Gyroscope"]
AXIS_NAMES = ["x", "y", "z"]

logging.getLogger("lightning.pytorch").setLevel(logging.ERROR)
logging.getLogger("pytorch_lightning").setLevel(logging.ERROR)


@dataclass
class RawTrial:
    subject_id: str
    label: int
    true_class: str
    condition: str
    condition_group: str
    file_name: str
    h5_path: Path


class SmallIMUCNN(nn.Module):
    def __init__(self, in_channels: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_channels, 64, kernel_size=9, padding=4),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(64, 128, kernel_size=7, padding=3),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(128, 128, kernel_size=5, padding=2),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.head = nn.Linear(128, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.net(x).squeeze(-1)
        return self.head(x).squeeze(-1)


class IMULSTM(nn.Module):
    def __init__(self, in_channels: int, hidden_size: int = 64) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=in_channels,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_size * 2),
            nn.Dropout(0.2),
            nn.Linear(hidden_size * 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.transpose(1, 2)
        output, _ = self.lstm(x)
        pooled = output.mean(dim=1)
        return self.head(pooled).squeeze(-1)


class ResidualBlock1D(nn.Module):
    def __init__(self, channels: int, kernel_size: int = 7) -> None:
        super().__init__()
        padding = kernel_size // 2
        self.net = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size=kernel_size, padding=padding),
            nn.BatchNorm1d(channels),
            nn.ReLU(),
            nn.Conv1d(channels, channels, kernel_size=kernel_size, padding=padding),
            nn.BatchNorm1d(channels),
        )
        self.activation = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.activation(x + self.net(x))


class ResNet1D(nn.Module):
    def __init__(self, in_channels: int, width: int = 64) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(in_channels, width, kernel_size=9, padding=4),
            nn.BatchNorm1d(width),
            nn.ReLU(),
        )
        self.stage1 = nn.Sequential(ResidualBlock1D(width), ResidualBlock1D(width))
        self.down1 = nn.Sequential(
            nn.Conv1d(width, width * 2, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm1d(width * 2),
            nn.ReLU(),
        )
        self.stage2 = nn.Sequential(ResidualBlock1D(width * 2), ResidualBlock1D(width * 2))
        self.down2 = nn.Sequential(
            nn.Conv1d(width * 2, width * 2, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm1d(width * 2),
            nn.ReLU(),
        )
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.head = nn.Linear(width * 2, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stage1(x)
        x = self.down1(x)
        x = self.stage2(x)
        x = self.down2(x)
        x = self.pool(x).squeeze(-1)
        return self.head(x).squeeze(-1)


def build_model(model_name: str, in_channels: int) -> nn.Module:
    if model_name == "cnn":
        return SmallIMUCNN(in_channels)
    if model_name == "lstm":
        return IMULSTM(in_channels)
    if model_name == "resnet1d":
        return ResNet1D(in_channels)
    raise ValueError(f"Unknown model: {model_name}")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    pl.seed_everything(seed, workers=True, verbose=False)
    torch.use_deterministic_algorithms(False)


def choose_accelerator(device_name: str) -> str:
    if device_name == "auto":
        if torch.backends.mps.is_available():
            return "mps"
        return "cpu"
    if device_name == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS was requested, but torch.backends.mps.is_available() is False.")
    return device_name


def choose_device(device_name: str) -> torch.device:
    return torch.device(choose_accelerator(device_name))


def decode_attr(value: object) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="ignore")
    if hasattr(value, "decode"):
        return value.decode("utf-8", errors="ignore")
    return str(value)


def load_trial_index(path: Path) -> list[RawTrial]:
    rows: list[RawTrial] = []
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            csv_path = Path(row["csv_path"])
            if row.get("h5_path"):
                h5_path = Path(row["h5_path"])
            else:
                h5_path = csv_path.parent / "rawData" / row["file_name"]
            if not h5_path.exists():
                raise FileNotFoundError(h5_path)
            rows.append(
                RawTrial(
                    subject_id=row["subject_id"],
                    label=int(row["label"]),
                    true_class=row["true_class"],
                    condition=row["condition"],
                    condition_group=row["condition_group"],
                    file_name=row["file_name"],
                    h5_path=h5_path,
                )
            )
    return rows


def get_sensor_label(sensor_group: h5py.Group) -> str | None:
    config = sensor_group.get("Configuration")
    if config is None:
        return None
    raw = config.attrs.get("Label 1") or config.attrs.get("Label 0")
    if raw is None:
        return None
    label = decode_attr(raw).strip().upper().replace(" ", "_")
    return label or None


def resample_2d(data: np.ndarray, target_len: int) -> np.ndarray:
    data = np.asarray(data, dtype=np.float32)
    if data.ndim == 1:
        data = data[:, None]
    if data.shape[0] == target_len:
        return data
    if data.shape[0] < 2:
        return np.zeros((target_len, data.shape[1]), dtype=np.float32)
    old_x = np.linspace(0.0, 1.0, data.shape[0], dtype=np.float32)
    new_x = np.linspace(0.0, 1.0, target_len, dtype=np.float32)
    out = np.empty((target_len, data.shape[1]), dtype=np.float32)
    for col in range(data.shape[1]):
        out[:, col] = np.interp(new_x, old_x, data[:, col]).astype(np.float32)
    return out


def read_imu_sequence(path: Path, target_len: int) -> tuple[np.ndarray, list[str]]:
    """Return sequence as [channels, time] and list of channel names."""
    sensor_data: dict[str, h5py.Group] = {}
    with h5py.File(path, "r") as handle:
        sensors = handle["Sensors"]
        for sensor_id in sensors:
            group = sensors[sensor_id]
            label = get_sensor_label(group)
            if label in SENSOR_ORDER:
                sensor_data[label] = group

        channels: list[np.ndarray] = []
        channel_names: list[str] = []
        for sensor_label in SENSOR_ORDER:
            group = sensor_data.get(sensor_label)
            for signal_name in SIGNAL_NAMES:
                if group is None or signal_name not in group:
                    arr = np.zeros((target_len, 3), dtype=np.float32)
                else:
                    arr = resample_2d(np.asarray(group[signal_name]), target_len)
                    if arr.shape[1] < 3:
                        arr = np.pad(arr, ((0, 0), (0, 3 - arr.shape[1])))
                    arr = arr[:, :3]
                for axis in range(3):
                    channels.append(arr[:, axis])
                    channel_names.append(f"{sensor_label}_{signal_name}_{AXIS_NAMES[axis]}")
    return np.stack(channels, axis=0).astype(np.float32), channel_names


def load_sequences(trials: list[RawTrial], target_len: int) -> tuple[np.ndarray, list[str]]:
    sequences: list[np.ndarray] = []
    channel_names: list[str] | None = None
    for idx, trial in enumerate(trials, start=1):
        sequence, names = read_imu_sequence(trial.h5_path, target_len)
        sequences.append(sequence)
        if channel_names is None:
            channel_names = names
        if idx % 25 == 0:
            print(f"loaded {idx}/{len(trials)} raw IMU files", flush=True)
    if channel_names is None:
        raise ValueError("No trials found.")
    return np.stack(sequences, axis=0), channel_names


def load_or_build_cache(
    trials: list[RawTrial], target_len: int, cache_path: Path
) -> tuple[np.ndarray, list[str]]:
    expected_paths = np.array([str(trial.h5_path) for trial in trials])
    if cache_path.exists():
        cached = np.load(cache_path, allow_pickle=True)
        cached_paths = cached["h5_paths"]
        if (
            int(cached["target_len"]) == target_len
            and len(cached_paths) == len(expected_paths)
            and np.all(cached_paths == expected_paths)
        ):
            print(f"using cached raw IMU tensor: {cache_path}", flush=True)
            return cached["x"].astype(np.float32), list(cached["channel_names"])

    print("building raw IMU tensor cache", flush=True)
    x, channel_names = load_sequences(trials, target_len)
    np.savez_compressed(
        cache_path,
        x=x,
        channel_names=np.array(channel_names),
        h5_paths=expected_paths,
        target_len=np.array(target_len),
    )
    print(f"saved raw IMU tensor cache: {cache_path}", flush=True)
    return x, channel_names


def default_channel_names() -> list[str]:
    return [
        f"{sensor_label}_{signal_name}_{axis_name}"
        for sensor_label in SENSOR_ORDER
        for signal_name in SIGNAL_NAMES
        for axis_name in AXIS_NAMES
    ]


def load_array_data(array_dir: Path) -> tuple[np.ndarray, np.ndarray, list[str]]:
    imu_path = array_dir / "imu.npy"
    gt_path = array_dir / "gt.npy"
    if not imu_path.exists() or not gt_path.exists():
        missing = [str(path) for path in [imu_path, gt_path] if not path.exists()]
        raise FileNotFoundError("missing extracted array file(s): " + ", ".join(missing))
    x = np.load(imu_path).astype(np.float32)
    y = np.load(gt_path).astype(np.int64)
    if x.ndim != 3:
        raise ValueError(f"Expected imu.npy shape [trials, channels, time], got {x.shape}")
    if y.ndim != 1:
        raise ValueError(f"Expected gt.npy shape [trials], got {y.shape}")
    if x.shape[0] != y.shape[0]:
        raise ValueError(f"imu.npy and gt.npy trial counts differ: {x.shape[0]} vs {y.shape[0]}")

    channel_path = array_dir / "channels_used.csv"
    if channel_path.exists():
        with channel_path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            channel_names = [row["channel_name"] for row in reader]
    else:
        channel_names = default_channel_names()
    return x, y, channel_names


def write_array_data(
    array_dir: Path,
    trials: list[RawTrial],
    x: np.ndarray,
    y: np.ndarray,
    channel_names: list[str],
    target_len: int,
) -> None:
    array_dir.mkdir(parents=True, exist_ok=True)
    np.save(array_dir / "imu.npy", x.astype(np.float32))
    np.save(array_dir / "gt.npy", y.astype(np.int64))
    with (array_dir / "channels_used.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["channel_index", "channel_name"])
        for idx, name in enumerate(channel_names):
            writer.writerow([idx, name])
    with (array_dir / "trial_metadata.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "row_index",
                "subject_id",
                "label",
                "true_class",
                "condition",
                "condition_group",
                "file_name",
                "h5_path",
            ]
        )
        for idx, trial in enumerate(trials):
            writer.writerow(
                [
                    idx,
                    trial.subject_id,
                    trial.label,
                    trial.true_class,
                    trial.condition,
                    trial.condition_group,
                    trial.file_name,
                    trial.h5_path,
                ]
            )
    metadata = {
        "num_trials": int(x.shape[0]),
        "num_channels": int(x.shape[1]),
        "target_len": int(target_len),
        "imu_file": "imu.npy",
        "label_file": "gt.npy",
        "trial_index_rows": len(trials),
    }
    with (array_dir / "metadata.json").open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2, sort_keys=True)


def load_or_build_arrays(
    trials: list[RawTrial],
    target_len: int,
    array_dir: Path | None,
    cache_path: Path | None,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    if array_dir is not None and (array_dir / "imu.npy").exists() and (array_dir / "gt.npy").exists():
        print(f"using extracted arrays: {array_dir}", flush=True)
        return load_array_data(array_dir)

    if cache_path is not None:
        x, channel_names = load_or_build_cache(trials, target_len, cache_path)
    else:
        print("building raw IMU tensor arrays", flush=True)
        x, channel_names = load_sequences(trials, target_len)
    y = np.array([trial.label for trial in trials], dtype=np.int64)
    if array_dir is not None:
        write_array_data(array_dir, trials, x, y, channel_names, target_len)
        print(f"saved extracted arrays: {array_dir}", flush=True)
    return x, y, channel_names


def fit_normalizer(x_train: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = x_train.mean(axis=(0, 2), keepdims=True)
    std = x_train.std(axis=(0, 2), keepdims=True)
    std = np.where(std < 1e-6, 1.0, std)
    return mean.astype(np.float32), std.astype(np.float32)


class RawIMUFoldDataModule(pl.LightningDataModule):
    def __init__(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
        x_test: np.ndarray,
        *,
        batch_size: int,
        seed: int,
    ) -> None:
        super().__init__()
        self.x_train = x_train
        self.y_train = y_train
        self.x_test = x_test
        self.batch_size = batch_size
        self.seed = seed

    def setup(self, stage: str | None = None) -> None:
        self.train_dataset = TensorDataset(
            torch.tensor(self.x_train, dtype=torch.float32),
            torch.tensor(self.y_train, dtype=torch.float32),
        )
        self.predict_dataset = TensorDataset(torch.tensor(self.x_test, dtype=torch.float32))

    def train_dataloader(self) -> DataLoader:
        generator = torch.Generator()
        generator.manual_seed(self.seed)
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            generator=generator,
        )

    def predict_dataloader(self) -> DataLoader:
        return DataLoader(self.predict_dataset, batch_size=self.batch_size, shuffle=False)


class RawIMULightningClassifier(pl.LightningModule):
    def __init__(
        self,
        *,
        model_name: str,
        in_channels: int,
        lr: float,
        pos_weight: float,
    ) -> None:
        super().__init__()
        self.save_hyperparameters()
        self.model = build_model(model_name, in_channels=in_channels)
        self.loss_fn = nn.BCEWithLogitsLoss(
            pos_weight=torch.tensor([pos_weight], dtype=torch.float32)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)

    def training_step(self, batch: tuple[torch.Tensor, torch.Tensor], batch_idx: int) -> torch.Tensor:
        xb, yb = batch
        loss = self.loss_fn(self(xb), yb)
        self.log(
            "train_loss",
            loss,
            on_step=False,
            on_epoch=True,
            prog_bar=False,
            batch_size=xb.shape[0],
        )
        return loss

    def predict_step(
        self, batch: tuple[torch.Tensor], batch_idx: int, dataloader_idx: int = 0
    ) -> torch.Tensor:
        (xb,) = batch
        return torch.sigmoid(self(xb))

    def configure_optimizers(self) -> torch.optim.Optimizer:
        return torch.optim.AdamW(self.parameters(), lr=self.hparams.lr, weight_decay=1e-3)


class LossHistoryCallback(pl.Callback):
    def __init__(self) -> None:
        self.loss_history: list[float] = []

    def on_train_epoch_end(
        self, trainer: pl.Trainer, pl_module: pl.LightningModule
    ) -> None:
        value = trainer.callback_metrics.get("train_loss")
        if value is not None:
            self.loss_history.append(float(value.detach().cpu()))


def train_one_fold(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    *,
    epochs: int,
    batch_size: int,
    lr: float,
    seed: int,
    model_name: str,
    accelerator: str,
) -> tuple[np.ndarray, list[float]]:
    set_seed(seed)
    class_counts = np.bincount(y_train, minlength=2).astype(np.float32)
    pos_weight = float(class_counts[0] / max(class_counts[1], 1.0))
    datamodule = RawIMUFoldDataModule(
        x_train,
        y_train,
        x_test,
        batch_size=batch_size,
        seed=seed,
    )
    model = RawIMULightningClassifier(
        model_name=model_name,
        in_channels=x_train.shape[1],
        lr=lr,
        pos_weight=pos_weight,
    )
    loss_callback = LossHistoryCallback()
    trainer = pl.Trainer(
        accelerator=accelerator,
        devices=1,
        max_epochs=epochs,
        callbacks=[loss_callback],
        enable_checkpointing=False,
        enable_model_summary=False,
        enable_progress_bar=False,
        logger=False,
        deterministic=False,
    )
    trainer.fit(model, datamodule=datamodule)
    predictions = trainer.predict(model, datamodule=datamodule)
    probs = torch.cat(predictions).detach().cpu().numpy()
    return probs.astype(np.float32), loss_callback.loss_history


def confusion_counts(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, int]:
    return {
        "tn": int(np.sum((y_true == 0) & (y_pred == 0))),
        "fp": int(np.sum((y_true == 0) & (y_pred == 1))),
        "fn": int(np.sum((y_true == 1) & (y_pred == 0))),
        "tp": int(np.sum((y_true == 1) & (y_pred == 1))),
    }


def roc_auc(y_true: np.ndarray, scores: np.ndarray) -> float | None:
    positives = scores[y_true == 1]
    negatives = scores[y_true == 0]
    if len(positives) == 0 or len(negatives) == 0:
        return None
    wins = 0.0
    total = len(positives) * len(negatives)
    for pos in positives:
        wins += float(np.sum(pos > negatives))
        wins += 0.5 * float(np.sum(pos == negatives))
    return wins / total


def compute_metrics(y_true: np.ndarray, probs: np.ndarray) -> dict[str, object]:
    y_pred = (probs >= 0.5).astype(int)
    counts = confusion_counts(y_true, y_pred)
    total = max(len(y_true), 1)
    normal_total = counts["tn"] + counts["fp"]
    patient_total = counts["tp"] + counts["fn"]
    predicted_patient_total = counts["tp"] + counts["fp"]
    specificity = counts["tn"] / normal_total if normal_total else math.nan
    sensitivity = counts["tp"] / patient_total if patient_total else math.nan
    precision = counts["tp"] / predicted_patient_total if predicted_patient_total else math.nan
    f1 = (
        2.0 * precision * sensitivity / (precision + sensitivity)
        if precision + sensitivity > 0
        else math.nan
    )
    return {
        "num_trials": int(len(y_true)),
        "accuracy": float(np.sum(y_true == y_pred) / total),
        "balanced_accuracy": float(np.nanmean([specificity, sensitivity])),
        "roc_auc": roc_auc(y_true, probs),
        "precision_patient": float(precision),
        "recall_patient": float(sensitivity),
        "f1_patient": float(f1),
        "sensitivity_patient_recall": float(sensitivity),
        "specificity_normal_recall": float(specificity),
        "confusion_matrix": counts,
    }


def flatten_metrics_for_wandb(
    metrics: dict[str, object], prefix: str = ""
) -> dict[str, object]:
    payload = {
        f"{prefix}{key}": value
        for key, value in metrics.items()
        if key != "confusion_matrix"
    }
    counts = metrics.get("confusion_matrix", {})
    if isinstance(counts, dict):
        payload.update(
            {
                f"{prefix}confusion_tn": counts.get("tn"),
                f"{prefix}confusion_fp": counts.get("fp"),
                f"{prefix}confusion_fn": counts.get("fn"),
                f"{prefix}confusion_tp": counts.get("tp"),
            }
        )
    return payload


def init_wandb(args: argparse.Namespace, config: dict[str, object]):
    if not args.wandb_project:
        return None
    try:
        import wandb
    except ImportError as exc:
        raise RuntimeError(
            "W&B logging requested but wandb is not installed. "
            "Install it with: python -m pip install wandb"
        ) from exc
    print(
        f"initializing W&B project={args.wandb_project} "
        f"run_name={args.wandb_run_name or '(auto)'}",
        flush=True,
    )
    return wandb.init(
        project=args.wandb_project,
        entity=args.wandb_entity,
        name=args.wandb_run_name,
        config=config,
        tags=args.wandb_tags or None,
        mode=getattr(args, "wandb_mode", "online"),
    )


def write_loss_history(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        fieldnames = [
            "global_step",
            "fold",
            "epoch",
            "test_subjects",
            "train_loss",
            "num_train_trials",
            "num_test_trials",
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_outputs(
    output_dir: Path,
    trials: list[RawTrial],
    channel_names: list[str],
    probs: np.ndarray,
    metrics: dict[str, object],
    args: argparse.Namespace,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    with (output_dir / "channels_used.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["channel_index", "channel_name"])
        for idx, name in enumerate(channel_names):
            writer.writerow([idx, name])

    with (output_dir / "trial_predictions.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "subject_id",
                "label",
                "true_class",
                "patient_probability",
                "predicted_label",
                "condition",
                "condition_group",
                "file_name",
                "h5_path",
            ]
        )
        for trial, prob in zip(trials, probs):
            writer.writerow(
                [
                    trial.subject_id,
                    trial.label,
                    trial.true_class,
                    f"{float(prob):.8f}",
                    int(prob >= 0.5),
                    trial.condition,
                    trial.condition_group,
                    trial.file_name,
                    trial.h5_path,
                ]
            )

    subject_rows = []
    for subject in sorted({trial.subject_id for trial in trials}):
        idx = [i for i, trial in enumerate(trials) if trial.subject_id == subject]
        label = trials[idx[0]].label
        mean_prob = float(np.mean(probs[idx]))
        subject_rows.append(
            {
                "subject_id": subject,
                "label": label,
                "true_class": "patient" if label else "normal",
                "num_trials": len(idx),
                "mean_patient_probability": mean_prob,
                "predicted_label": int(mean_prob >= 0.5),
            }
        )
    with (output_dir / "subject_predictions.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "subject_id",
                "label",
                "true_class",
                "num_trials",
                "mean_patient_probability",
                "predicted_label",
            ],
        )
        writer.writeheader()
        writer.writerows(subject_rows)

    payload = dict(metrics)
    payload.update(
        {
            "target_length": args.target_len,
            "num_channels": len(channel_names),
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "learning_rate": args.lr,
            "device": args.device_used,
            "model": args.model,
            "cv_mode": args.cv_mode,
            "num_folds": args.num_folds,
            "array_dir": str(args.array_dir) if args.array_dir else None,
            "input": "extracted raw h5 accelerometer+gyroscope arrays",
        }
    )
    with (output_dir / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)

    summary = [
        "# Raw IMU Deep Learning Run Summary",
        "",
        "This is a technical proof of concept, not a clinically validated model.",
        "",
        "## Input",
        "",
        f"- Trials: {len(trials)}",
        f"- Channels: {len(channel_names)}",
        f"- Fixed sequence length: {args.target_len}",
        "- Signals: accelerometer xyz + gyroscope xyz",
        "- Sensor order: " + ", ".join(SENSOR_ORDER),
        "",
        "## Evaluation",
        "",
        f"- Cross-validation: {args.cv_mode}",
        f"- Folds: {metrics['num_folds']}",
        "- Training framework: PyTorch Lightning",
        f"- Device: {args.device_used}",
        f"- Model: {args.model}",
        "",
        "## Metrics",
        "",
        f"- Accuracy: {metrics['accuracy']:.4f}",
        f"- Balanced accuracy: {metrics['balanced_accuracy']:.4f}",
        f"- ROC-AUC: {metrics['roc_auc']}",
        f"- Patient precision: {metrics['precision_patient']:.4f}",
        f"- Patient recall: {metrics['recall_patient']:.4f}",
        f"- Patient F1-score: {metrics['f1_patient']:.4f}",
        f"- Confusion matrix: {metrics['confusion_matrix']}",
        "",
    ]
    (output_dir / "run_summary.md").write_text("\n".join(summary), encoding="utf-8")


def build_subject_folds(
    trials: list[RawTrial],
    *,
    cv_mode: str,
    num_folds: int,
    seed: int,
) -> list[list[str]]:
    label_by_subject: dict[str, int] = {}
    for trial in trials:
        existing = label_by_subject.get(trial.subject_id)
        if existing is not None and existing != trial.label:
            raise ValueError(f"Subject {trial.subject_id} has mixed labels.")
        label_by_subject[trial.subject_id] = trial.label

    subjects = sorted(label_by_subject)
    if cv_mode == "subject-loo":
        return [[subject] for subject in subjects]
    if cv_mode != "subject-kfold":
        raise ValueError(f"Unknown cv_mode: {cv_mode}")
    if num_folds < 2:
        raise ValueError("--num-folds must be at least 2 for subject-kfold.")
    if num_folds > len(subjects):
        raise ValueError(f"--num-folds={num_folds} exceeds subject count {len(subjects)}.")

    rng = random.Random(seed)
    by_label = {
        0: [subject for subject in subjects if label_by_subject[subject] == 0],
        1: [subject for subject in subjects if label_by_subject[subject] == 1],
    }
    folds: list[list[str]] = [[] for _ in range(num_folds)]
    for label_subjects in by_label.values():
        rng.shuffle(label_subjects)
        for idx, subject in enumerate(label_subjects):
            folds[idx % num_folds].append(subject)
    return [sorted(fold) for fold in folds if fold]


def run(args: argparse.Namespace) -> dict[str, object]:
    set_seed(args.seed)
    accelerator = choose_accelerator(args.device)
    args.device_used = accelerator
    print(f"using accelerator: {accelerator}", flush=True)
    wandb_run = init_wandb(
        args,
        {
            "baseline": "raw_imu",
            "model": args.model,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "learning_rate": args.lr,
            "seed": args.seed,
            "device": args.device_used,
            "target_len": args.target_len,
            "trial_index": str(args.trial_index),
            "array_dir": str(args.array_dir) if args.array_dir else None,
            "cache_path": str(args.cache_path),
            "output_dir": str(args.output_dir),
            "cv_mode": args.cv_mode,
            "num_folds": args.num_folds,
        },
    )
    trials = load_trial_index(args.trial_index)
    x, y, channel_names = load_or_build_arrays(
        trials,
        args.target_len,
        args.array_dir,
        args.cache_path,
    )
    if x.shape[0] != len(trials):
        raise ValueError(
            f"Array trial count {x.shape[0]} does not match trial index rows {len(trials)}."
        )
    index_y = np.array([trial.label for trial in trials], dtype=np.int64)
    if not np.array_equal(y, index_y):
        raise ValueError("gt.npy labels do not match labels in --trial-index.")
    subjects = sorted({trial.subject_id for trial in trials})
    folds = build_subject_folds(
        trials,
        cv_mode=args.cv_mode,
        num_folds=args.num_folds,
        seed=args.seed,
    )
    probs = np.full(len(trials), np.nan, dtype=np.float32)
    loss_rows: list[dict[str, object]] = []
    global_step = 0
    if wandb_run is not None:
        wandb_run.config.update(
            {
                "num_channels": len(channel_names),
                "num_trials": len(trials),
                "num_subjects": len(subjects),
                "actual_num_folds": len(folds),
                "normal_subject_count": len({t.subject_id for t in trials if t.label == 0}),
                "patient_subject_count": len({t.subject_id for t in trials if t.label == 1}),
            },
            allow_val_change=True,
        )
        wandb_run.define_metric("global_step")
        wandb_run.define_metric("train_loss", step_metric="global_step")
        wandb_run.define_metric("fold_*", step_metric="fold")

    for fold_idx, test_subjects in enumerate(folds, start=1):
        test_subject_set = set(test_subjects)
        test_mask = np.array([trial.subject_id in test_subject_set for trial in trials])
        train_mask = ~test_mask
        mean, std = fit_normalizer(x[train_mask])
        x_train = (x[train_mask] - mean) / std
        x_test = (x[test_mask] - mean) / std
        test_subject_text = ",".join(test_subjects)
        print(
            f"fold {fold_idx:02d}/{len(folds)} test_subjects={test_subject_text} "
            f"train_trials={int(train_mask.sum())} test_trials={int(test_mask.sum())}",
            flush=True,
        )
        fold_probs, loss_history = train_one_fold(
            x_train,
            y[train_mask],
            x_test,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            seed=args.seed + fold_idx,
            model_name=args.model,
            accelerator=accelerator,
        )
        probs[test_mask] = fold_probs
        for epoch_idx, train_loss in enumerate(loss_history, start=1):
            global_step += 1
            loss_row = {
                "global_step": global_step,
                "fold": fold_idx,
                "epoch": epoch_idx,
                "test_subjects": test_subject_text,
                "train_loss": train_loss,
                "num_train_trials": int(train_mask.sum()),
                "num_test_trials": int(test_mask.sum()),
            }
            loss_rows.append(loss_row)
            if wandb_run is not None:
                wandb_run.log(
                    {
                        "global_step": global_step,
                        "fold": fold_idx,
                        "epoch": epoch_idx,
                        "fold_epoch": epoch_idx,
                        "train_loss": train_loss,
                        "test_subjects": test_subject_text,
                        "num_train_trials": int(train_mask.sum()),
                        "num_test_trials": int(test_mask.sum()),
                    }
                )
        if wandb_run is not None:
            fold_metrics = compute_metrics(y[test_mask], fold_probs)
            fold_payload = flatten_metrics_for_wandb(fold_metrics, prefix="fold_")
            fold_payload.update(
                {
                    "fold": fold_idx,
                    "test_subjects": test_subject_text,
                    "num_train_trials": int(train_mask.sum()),
                    "num_test_trials": int(test_mask.sum()),
                }
            )
            wandb_run.log(fold_payload)

    metrics = compute_metrics(y, probs)
    metrics["normal_subjects"] = sorted({t.subject_id for t in trials if t.label == 0})
    metrics["patient_subjects"] = sorted({t.subject_id for t in trials if t.label == 1})
    metrics["cv_mode"] = args.cv_mode
    metrics["num_folds"] = len(folds)
    metrics["fold_subjects"] = folds
    write_outputs(args.output_dir, trials, channel_names, probs, metrics, args)
    write_loss_history(args.output_dir / "loss_history.csv", loss_rows)
    if wandb_run is not None:
        wandb_run.log(flatten_metrics_for_wandb(metrics))
        wandb_run.finish()
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Raw IMU deep patient classifier.")
    parser.add_argument("--trial-index", type=Path, default=DEFAULT_TRIAL_INDEX)
    parser.add_argument(
        "--array-dir",
        type=Path,
        default=DEFAULT_ARRAY_DIR,
        help="Directory containing extracted imu.npy and gt.npy arrays.",
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--target-len", type=int, default=512)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--cache-path", type=Path, default=DEFAULT_CACHE_PATH)
    parser.add_argument(
        "--cv-mode",
        choices=["subject-kfold", "subject-loo"],
        default="subject-kfold",
        help="Subject-grouped CV mode. subject-kfold defaults to 5 folds.",
    )
    parser.add_argument("--num-folds", type=int, default=5)
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "mps"],
        default="auto",
        help="Training device. auto uses MPS on Apple Silicon when available.",
    )
    parser.add_argument(
        "--model",
        choices=["cnn", "lstm", "resnet1d"],
        default="resnet1d",
        help="Deep baseline architecture to train.",
    )
    parser.add_argument(
        "--wandb-project",
        default=None,
        help="Enable W&B logging by setting the project name.",
    )
    parser.add_argument("--wandb-entity", default=None, help="Optional W&B entity/team.")
    parser.add_argument("--wandb-run-name", default=None, help="Optional W&B run name.")
    parser.add_argument(
        "--wandb-tags",
        nargs="*",
        default=None,
        help="Optional W&B tags, separated by spaces.",
    )
    parser.add_argument(
        "--wandb-mode",
        choices=["online", "offline", "disabled"],
        default="online",
        help="W&B mode to use when --wandb-project is set.",
    )
    return parser.parse_args()


def main() -> None:
    metrics = run(parse_args())
    print(json.dumps(metrics, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
