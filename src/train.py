import argparse
from dotenv import load_dotenv
import csv
from datetime import datetime
import json
import os
import random
import time
from pathlib import Path

import mlflow
import numpy as np
from sklearn.metrics import roc_auc_score

import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from src.dataset import ImageRecord, ChestXrayDataset
from src.models import ChestXrayClassifier


def load_directory_records(metadata_path: Path, image_dir: Path) -> tuple[list[ImageRecord], list[str]]:
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Diagnosis metadata CSV not found: {metadata_path}")
    if not image_dir.is_dir():
        raise FileNotFoundError(f"Image directory not found: {image_dir}")

    metadata_by_image: dict[str, tuple[str, tuple[str, ...]]] = {}
    with metadata_path.open(newline="", encoding="utf-8-sig") as metadata_file:
        reader = csv.DictReader(metadata_file)
        required_columns = {"Image Index", "Finding Labels", "Patient ID"}
        if reader.fieldnames is None or not required_columns.issubset(reader.fieldnames):
            raise ValueError(
                f"{metadata_path} must contain columns {sorted(required_columns)}"
            )
        for row in reader:
            metadata_by_image[row["Image Index"]] = (
                row["Patient ID"],
                tuple(row["Finding Labels"].split("|")),
            )

    records: list[ImageRecord] = []
    for image_path in sorted(image_dir.iterdir(), key=lambda path: path.name):
        if not image_path.is_file():
            continue
        metadata = metadata_by_image.get(image_path.name)
        if metadata is None:
            continue
        patient_id, labels = metadata
        records.append(ImageRecord(path=image_path, patient_id=patient_id, labels=labels))

    if not records:
        raise ValueError(f"No labeled images found in {image_dir}")
    label_names = sorted({label for record in records for label in record.labels})
    return records, label_names


def make_loaders(
    train_records: list[ImageRecord],
    validation_records: list[ImageRecord],
    label_names: list[str],
    image_size: int,
    batch_size: int,
    workers: int,
    seed: int,
) -> tuple[DataLoader, DataLoader]:
    train_dataset = ChestXrayDataset(train_records, label_names, image_size)
    validation_dataset = ChestXrayDataset(validation_records, label_names, image_size)
    generator = torch.Generator().manual_seed(seed)
    loader_options = {
        "batch_size": batch_size,
        "num_workers": workers,
        "pin_memory": torch.cuda.is_available(),
        "persistent_workers": workers > 0,
    }
    return (
        DataLoader(train_dataset, shuffle=True, generator=generator, **loader_options),
        DataLoader(validation_dataset, shuffle=False, **loader_options),
    )


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool,
) -> tuple[float, dict[str, float]]:
    model.eval()
    targets: list[np.ndarray] = []
    probabilities: list[np.ndarray] = []
    with torch.inference_mode():
        for images, labels in tqdm(loader, desc="Validation", leave=False):
            images = images.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                logits = model(images)
            targets.append(labels.numpy())
            probabilities.append(torch.sigmoid(logits.float()).cpu().numpy())

    target_array = np.concatenate(targets)
    probability_array = np.concatenate(probabilities)
    aucs: dict[str, float] = {}
    for index, label in enumerate(loader.dataset.label_indices):
        if np.unique(target_array[:, index]).size == 2:
            aucs[label] = float(
                roc_auc_score(target_array[:, index], probability_array[:, index])
            )
    if not aucs:
        raise ValueError("Validation split has no labels with both positive and negative examples")
    return float(np.mean(list(aucs.values()))), aucs


def save_checkpoint(path: Path, checkpoint: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(path.name + ".tmp")
    torch.save(checkpoint, temporary_path)
    temporary_path.replace(path)


def train(args: argparse.Namespace) -> None:
    tracking_uri = (
        getattr(args, "mlflow_tracking_uri", None)
        or os.getenv("MLFLOW_TRACKING_URI")
        or "sqlite:///mlruns/mlflow.db"
    )
    mlflow.set_tracking_uri(tracking_uri)
    registry_uri = os.getenv("MLFLOW_REGISTRY_URI")
    if registry_uri:
        mlflow.set_registry_uri(registry_uri)
    mlflow.set_experiment(
        getattr(args, "mlflow_experiment", "chest-x-ray-classifier")
    )
    with mlflow.start_run():
        _train_model(args)


def _train_model(args: argparse.Namespace) -> None:
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    train_records, train_label_names = load_directory_records(args.metadata, args.train_dir)
    validation_records, validation_label_names = load_directory_records(
        args.metadata, args.validation_dir
    )
    label_names = sorted(set(train_label_names) | set(validation_label_names))
    dataset_image_count = len(train_records) + len(validation_records)
    if args.max_images is not None:
        if args.max_images < 1:
            raise ValueError("--max-images must be positive")
        sample_size = min(args.max_images, len(train_records))
        sample_indices = np.random.default_rng(args.seed).choice(
            len(train_records),
            size=sample_size,
            replace=False,
        )
        train_records = [train_records[index] for index in sample_indices]
    train_loader, validation_loader = make_loaders(
        train_records=train_records,
        validation_records=validation_records,
        label_names=label_names,
        image_size=args.image_size,
        batch_size=args.batch_size,
        workers=args.workers,
        seed=args.seed,
    )
    train_targets = np.zeros((len(train_records), len(label_names)), dtype=np.float32)
    label_indices = {name: index for index, name in enumerate(label_names)}
    for row_index, record in enumerate(train_records):
        train_targets[row_index, [label_indices[label] for label in record.labels]] = 1
    positives = train_targets.sum(axis=0)
    missing_labels = [
        label_names[index] for index, count in enumerate(positives) if count == 0
    ]
    if missing_labels:
        raise ValueError(
            "Training split has no positive examples for: " + ", ".join(missing_labels)
        )
    negatives = len(train_targets) - positives
    positive_weights = torch.tensor(
        np.minimum(negatives / np.maximum(positives, 1), 20.0),
        dtype=torch.float32,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mlflow.log_params(
        {
            "metadata": str(args.metadata),
            "train_dir": str(args.train_dir),
            "validation_dir": str(args.validation_dir),
            "dataset_images": dataset_image_count,
            "sampled_images": len(train_records),
            "train_images": len(train_records),
            "validation_images": len(validation_records),
            "train_patients": len({record.patient_id for record in train_records}),
            "validation_patients": len(
                {record.patient_id for record in validation_records}
            ),
            "image_size": args.image_size,
            "batch_size": args.batch_size,
            "workers": args.workers,
            "epochs": args.epochs,
            "learning_rate": args.learning_rate,
            "patience": args.patience,
            "seed": args.seed,
            "max_images": args.max_images,
            "device": str(device),
            "labels": ", ".join(label_names),
        }
    )
    model = ChestXrayClassifier(num_labels=len(label_names)).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=positive_weights.to(device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = args.output_dir / "chest_xray_classifier_best.pt"
    latest_checkpoint_path = args.output_dir / "chest_xray_classifier_latest.pt"
    args.metrics_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    metrics_path = args.metrics_dir / f"training_metrics_{timestamp}.json"
    history: list[dict[str, object]] = []
    best_macro_auc = -1.0
    epochs_without_improvement = 0
    start_epoch = 1

    resume_path = getattr(args, "resume", None)
    if resume_path is not None:
        resume_path = Path(resume_path)
        if not resume_path.is_file():
            raise FileNotFoundError(f"Resume checkpoint not found: {resume_path}")
        checkpoint = torch.load(resume_path, map_location=device, weights_only=True)
        if checkpoint.get("label_names") != label_names:
            raise ValueError(
                "Resume checkpoint labels do not match the current train/validation data"
            )
        if checkpoint.get("image_size") != args.image_size:
            raise ValueError(
                "Resume checkpoint image_size does not match --image-size "
                f"({checkpoint.get('image_size')} != {args.image_size})"
            )
        model.load_state_dict(checkpoint["model_state_dict"])
        if "optimizer_state_dict" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        if "scaler_state_dict" in checkpoint:
            scaler.load_state_dict(checkpoint["scaler_state_dict"])
        history = list(checkpoint.get("history", []))
        best_macro_auc = float(
            checkpoint.get(
                "best_validation_macro_auroc",
                checkpoint.get("validation_macro_auroc", -1.0),
            )
        )
        epochs_without_improvement = int(
            checkpoint.get("epochs_without_improvement", 0)
        )
        start_epoch = int(checkpoint.get("epoch", 0)) + 1
        print(
            f"Resuming from {resume_path} at epoch {start_epoch - 1}; "
            f"training through epoch {args.epochs}",
            flush=True,
        )

    print(
        f"Training on {len(train_loader.dataset):,} images; "
        f"validating on {len(validation_loader.dataset):,}; "
        f"{len(label_names)} labels; device={device}",
        flush=True,
    )
    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        start = time.monotonic()
        total_loss = 0.0
        seen = 0
        progress = tqdm(
            train_loader,
            desc=f"Epoch {epoch}/{args.epochs}",
            leave=False,
        )
        for images, labels in progress:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                logits = model(images)
                loss = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            batch_count = len(images)
            total_loss += loss.item() * batch_count
            seen += batch_count
            progress.set_postfix(loss=f"{total_loss / seen:.4f}")

        macro_auc, aucs = evaluate(model, validation_loader, device, use_amp)
        epoch_seconds = time.monotonic() - start
        epoch_metrics: dict[str, object] = {
            "epoch": epoch,
            "train_loss": total_loss / seen,
            "validation_macro_auroc": macro_auc,
            "validation_auroc_by_label": aucs,
            "seconds": epoch_seconds,
        }
        history.append(epoch_metrics)
        mlflow.log_metrics(
            {
                "train_loss": total_loss / seen,
                "validation_macro_auroc": macro_auc,
                "epoch_seconds": epoch_seconds,
                **{
                    f"validation_auroc_{label.lower().replace(' ', '_')}": auc
                    for label, auc in aucs.items()
                },
            },
            step=epoch,
        )
        print(
            f"Epoch {epoch}/{args.epochs}: "
            f"train_loss={total_loss / seen:.4f}, "
            f"validation_macro_auroc={macro_auc:.4f}",
            flush=True,
        )
        if macro_auc > best_macro_auc:
            best_macro_auc = macro_auc
            epochs_without_improvement = 0
            save_checkpoint(
                checkpoint_path,
                {
                    "model_state_dict": {
                        name: tensor.detach().cpu()
                        for name, tensor in model.state_dict().items()
                    },
                    "label_names": label_names,
                    "image_size": args.image_size,
                    "normalization": {"mean": 0.5, "std": 0.5},
                    "validation_macro_auroc": macro_auc,
                    "epoch": epoch,
                },
            )
        else:
            epochs_without_improvement += 1

        metrics_path.write_text(
            json.dumps(
                {
                    "dataset": "NIH ChestX-ray14",
                    "metadata": str(args.metadata),
                    "train_dir": str(args.train_dir),
                    "dataset_images": dataset_image_count,
                    "sampled_images": len(train_records),
                    "seed": args.seed,
                    "validation_dir": str(args.validation_dir),
                    "device": str(device),
                    "train_images": len(train_records),
                    "validation_images": len(validation_records),
                    "train_patients": len({record.patient_id for record in train_records}),
                    "validation_patients": len(
                        {record.patient_id for record in validation_records}
                    ),
                    "labels": label_names,
                    "best_validation_macro_auroc": best_macro_auc,
                    "history": history,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        save_checkpoint(
            latest_checkpoint_path,
            {
                "model_state_dict": {
                    name: tensor.detach().cpu()
                    for name, tensor in model.state_dict().items()
                },
                "optimizer_state_dict": optimizer.state_dict(),
                "scaler_state_dict": scaler.state_dict(),
                "label_names": label_names,
                "image_size": args.image_size,
                "normalization": {"mean": 0.5, "std": 0.5},
                "validation_macro_auroc": macro_auc,
                "best_validation_macro_auroc": best_macro_auc,
                "epochs_without_improvement": epochs_without_improvement,
                "epoch": epoch,
                "history": history,
            },
        )
        if epochs_without_improvement >= args.patience:
            print(
                f"Early stopping triggered after {epochs_without_improvement} "
                f"epochs without validation improvement",
                flush=True,
            )
            break

    print(f"Best checkpoint: {checkpoint_path}")
    print(f"Latest resumable checkpoint: {latest_checkpoint_path}")
    print(f"Metrics: {metrics_path}")
    mlflow.log_artifact(str(checkpoint_path))
    mlflow.log_artifact(str(latest_checkpoint_path))
    mlflow.log_artifact(str(metrics_path))


def parse_args() -> argparse.Namespace:
    load_dotenv(dotenv_path=Path(__file__).resolve().parents[1] / ".env")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, default=Path("data/raw/Data_Entry_2017.csv"))
    parser.add_argument("--train-dir", type=Path, default=Path("data/processed/train"))
    parser.add_argument("--validation-dir", type=Path, default=Path("data/processed/val"))
    parser.add_argument("--output-dir", type=Path, default=Path("models"))
    parser.add_argument("--metrics-dir", type=Path, default=Path("logs"))
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument(
        "--max-images",
        type=int,
        help="Randomly sample at most this many images (the default trains on all images)",
    )
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument(
        "--mlflow-tracking-uri",
        default=os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlruns/mlflow.db"),
        help="MLflow tracking URI",
    )
    parser.add_argument(
        "--mlflow-experiment",
        default="chest-x-ray-classifier",
        help="MLflow experiment name",
    )
    parser.add_argument("--patience", type=int, default=5,
                        help="Stop after this many epochs without validation improvement")
    parser.add_argument(
        "--resume",
        type=Path,
        help=(
            "Continue from a saved checkpoint (use the *_latest.pt checkpoint "
            "to restore optimizer state)"
        ),
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    if args.batch_size < 1 or args.image_size < 32 or args.workers < 0:
        parser.error("--batch-size must be positive, --image-size at least 32, and --workers non-negative")
    if args.learning_rate <= 0:
        parser.error("--learning-rate must be positive")
    if args.patience < 1:
        parser.error("--patience must be positive")
    if args.resume is not None and not args.resume.is_file():
        parser.error(f"--resume checkpoint not found: {args.resume}")
    return args


if __name__ == "__main__":
    train(parse_args())
