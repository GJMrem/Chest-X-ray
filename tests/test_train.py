import csv
import json
import sys
from argparse import Namespace

import mlflow
import torch
from torch.utils.data import DataLoader

from src.models import ChestXrayClassifier
from src.dataset import ChestXrayDataset, ImageRecord
from src.preprocess import create_splits, move_images
import src.train as train_module
from src.train import evaluate, load_directory_records


def test_parse_args_uses_mlflow_tracking_uri_from_environment(monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://mlflow.example:5000")
    monkeypatch.setattr(sys, "argv", ["train.py"])

    args = train_module.parse_args()

    assert args.mlflow_tracking_uri == "http://mlflow.example:5000"


def test_parse_args_accepts_resume_checkpoint(tmp_path, monkeypatch):
    checkpoint = tmp_path / "chest_xray_classifier_latest.pt"
    torch.save({"epoch": 2}, checkpoint)
    monkeypatch.setattr(
        sys,
        "argv",
        ["train.py", "--resume", str(checkpoint), "--epochs", "5"],
    )

    args = train_module.parse_args()

    assert args.resume == checkpoint
    assert args.epochs == 5


def test_dataset_encodes_multiple_findings(tmp_path):
    from PIL import Image

    image_path = tmp_path / "image.png"
    Image.new("L", (16, 16), color=128).save(image_path)
    dataset = ChestXrayDataset(
        [ImageRecord(image_path, "patient-1", ("Effusion", "Mass"))],
        ["Effusion", "Mass", "No Finding"],
        image_size=32,
    )

    image, target = dataset[0]

    assert image.shape == (1, 32, 32)
    assert torch.allclose(target, torch.tensor([1.0, 1.0, 0.0]))


def test_model_outputs_one_score_per_label():
    model = ChestXrayClassifier(num_labels=3)

    logits = model(torch.zeros(2, 1, 64, 64))

    assert logits.shape == (2, 3)


def test_validation_split_keeps_patients_separate(tmp_path):
    from PIL import Image

    raw_dir = tmp_path / "data" / "raw"
    image_source_dir = raw_dir / "images_001"
    image_source_dir.mkdir(parents=True)
    processed_dir = tmp_path / "data" / "processed"
    metadata_path = raw_dir / "Data_Entry_2017.csv"
    source_split_path = raw_dir / "train_val_list.txt"
    train_split_path = raw_dir / "train_list.txt"
    validation_split_path = raw_dir / "validation_list.txt"
    test_split_path = raw_dir / "test_list.txt"
    image_names = [f"{index}.png" for index in range(10)]
    with metadata_path.open("w", newline="", encoding="utf-8") as metadata_file:
        writer = csv.DictWriter(
            metadata_file,
            fieldnames=["Image Index", "Finding Labels", "Patient ID"],
        )
        writer.writeheader()
        for index, image_name in enumerate(image_names):
            writer.writerow(
                {
                    "Image Index": image_name,
                    "Finding Labels": "No Finding" if index % 2 else "Effusion",
                    "Patient ID": f"patient-{index // 2}",
                }
            )
            Image.new("L", (16, 16)).save(image_source_dir / image_name)
        writer.writerow(
            {
                "Image Index": "test.png",
                "Finding Labels": "No Finding",
                "Patient ID": "test-patient",
            }
        )
    Image.new("L", (16, 16)).save(image_source_dir / "test.png")
    source_split_path.write_text(
        "\n".join(image_names) + "\n",
        encoding="utf-8",
    )
    test_split_path.write_text("test.png\n", encoding="utf-8")
    create_splits(
        metadata_path,
        source_split_path,
        train_split_path,
        validation_split_path,
        validation_fraction=0.2,
    )
    move_images(
        raw_dir,
        processed_dir,
        train_split_path,
        validation_split_path,
        test_split_path,
    )

    train_records, _ = load_directory_records(metadata_path, processed_dir / "train")
    validation_records, _ = load_directory_records(metadata_path, processed_dir / "val")
    train_patients = {record.patient_id for record in train_records}
    validation_patients = {record.patient_id for record in validation_records}
    assert train_patients.isdisjoint(validation_patients)
    assert (processed_dir / "test" / "test.png").is_file()


def test_evaluate_returns_per_label_and_macro_auc(tmp_path):
    from PIL import Image

    pixel_values = [20, 80, 170, 240]
    labels = [("Finding B",), ("Finding B",), ("Finding A",), ("Finding A",)]
    records = []
    for index, (pixel_value, findings) in enumerate(zip(pixel_values, labels, strict=True)):
        image_path = tmp_path / f"{index}.png"
        Image.new("L", (16, 16), color=pixel_value).save(image_path)
        records.append(ImageRecord(image_path, f"patient-{index}", findings))
    dataset = ChestXrayDataset(records, ["Finding A", "Finding B"], image_size=32)
    loader = DataLoader(dataset, batch_size=2)

    class MeanScore(torch.nn.Module):
        def forward(self, images):
            score = images.mean(dim=(1, 2, 3))
            return torch.stack((score, -score), dim=1)

    macro_auc, aucs = evaluate(MeanScore(), loader, torch.device("cpu"), use_amp=False)

    assert macro_auc == 1.0
    assert aucs == {"Finding A": 1.0, "Finding B": 1.0}


def test_train_writes_checkpoint_and_metrics(tmp_path, monkeypatch):
    from PIL import Image

    monkeypatch.chdir(tmp_path)

    class TinyClassifier(torch.nn.Module):
        def __init__(self, num_labels):
            super().__init__()
            self.classifier = torch.nn.Linear(1, num_labels)

        def forward(self, images):
            return self.classifier(images.mean(dim=(1, 2, 3)).unsqueeze(1))

    monkeypatch.setattr(train_module, "ChestXrayClassifier", TinyClassifier)

    raw_dir = tmp_path / "data" / "raw"
    raw_dir.mkdir(parents=True)
    metadata_path = raw_dir / "Data_Entry_2017.csv"
    processed_dir = tmp_path / "data" / "processed"
    train_dir = processed_dir / "train"
    validation_dir = processed_dir / "val"
    train_dir.mkdir(parents=True)
    validation_dir.mkdir()
    rows = [
        ("train_0.png", "Finding A"),
        ("train_1.png", "Finding B"),
        ("train_2.png", "Finding A|Finding B"),
        ("train_3.png", "Finding A"),
        ("validation_0.png", "Finding A"),
        ("validation_1.png", "Finding B"),
        ("validation_2.png", "Finding A|Finding B"),
        ("validation_3.png", "Finding B"),
    ]
    with metadata_path.open("w", newline="", encoding="utf-8") as metadata_file:
        writer = csv.DictWriter(
            metadata_file,
            fieldnames=["Image Index", "Finding Labels", "Patient ID"],
        )
        writer.writeheader()
        for index, (image_name, findings) in enumerate(rows):
            writer.writerow(
                {
                    "Image Index": image_name,
                    "Finding Labels": findings,
                    "Patient ID": f"patient-{index}",
                }
            )
            image_dir = train_dir if index < 4 else validation_dir
            Image.new("L", (16, 16), color=index * 30).save(image_dir / image_name)

    output_dir = tmp_path / "output"
    metrics_dir = tmp_path / "logs"
    tracking_uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    previous_tracking_uri = mlflow.get_tracking_uri()

    try:
        train_module.train(
            Namespace(
                seed=42,
                max_images=None,
                metadata=metadata_path,
                train_dir=train_dir,
                validation_dir=validation_dir,
                image_size=32,
                batch_size=2,
                workers=0,
                output_dir=output_dir,
                metrics_dir=metrics_dir,
                epochs=1,
                learning_rate=1e-3,
                patience=1,
                mlflow_tracking_uri=tracking_uri,
                mlflow_experiment="test-training",
            )
        )

        checkpoint = torch.load(
            output_dir / "chest_xray_classifier_best.pt",
            map_location="cpu",
            weights_only=True,
        )
        latest_checkpoint = torch.load(
            output_dir / "chest_xray_classifier_latest.pt",
            map_location="cpu",
            weights_only=True,
        )
        metrics_files = list(metrics_dir.glob("training_metrics_*.json"))
        assert len(metrics_files) == 1
        metrics = json.loads(metrics_files[0].read_text(encoding="utf-8"))
        assert checkpoint["label_names"] == ["Finding A", "Finding B"]
        assert latest_checkpoint["epoch"] == 1
        assert "optimizer_state_dict" in latest_checkpoint
        assert "scaler_state_dict" in latest_checkpoint
        assert metrics["train_images"] == 4
        assert metrics["validation_images"] == 4
        assert len(metrics["history"]) == 1

        experiment = mlflow.get_experiment_by_name("test-training")
        assert experiment is not None
        run = mlflow.search_runs(
            experiment_ids=[experiment.experiment_id],
            output_format="list",
        )[0]
        assert run.data.params["batch_size"] == "2"
        assert run.data.metrics["validation_macro_auroc"] >= 0
        artifact_names = {
            artifact.path
            for artifact in mlflow.MlflowClient().list_artifacts(run.info.run_id)
        }
        assert artifact_names == {
            "chest_xray_classifier_best.pt",
            "chest_xray_classifier_latest.pt",
            metrics_files[0].name,
        }
    finally:
        mlflow.set_tracking_uri(previous_tracking_uri)
