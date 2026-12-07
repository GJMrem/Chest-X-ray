from pathlib import Path
from dataclasses import dataclass
from PIL import Image
import csv

import numpy as np
import torch
from torch.utils.data import Dataset


@dataclass(frozen=True)
class ImageRecord:
    path: Path
    patient_id: str
    labels: tuple[str, ...]


class ChestXrayDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    def __init__(
        self,
        records: list[ImageRecord],
        label_names: list[str],
        image_size: int,
    ) -> None:
        self.records = records
        self.image_size = image_size
        self.label_indices = {name: index for index, name in enumerate(label_names)}

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        record = self.records[index]
        with Image.open(record.path) as source:
            image = source.convert("L").resize(
                (self.image_size, self.image_size),
                Image.Resampling.BILINEAR,
            )
            pixels = np.asarray(image, dtype=np.float32).copy() / 255.0
        image_tensor = torch.from_numpy(pixels).unsqueeze(0).sub_(0.5).div_(0.5)

        target = torch.zeros(len(self.label_indices), dtype=torch.float32)
        target[[self.label_indices[label] for label in record.labels]] = 1.0
        return image_tensor, target


def load_records(metadata_path: Path, image_dir: Path) -> tuple[list[ImageRecord], list[str]]:
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Diagnosis metadata CSV not found: {metadata_path}")
    if not image_dir.is_dir():
        raise FileNotFoundError(f"Image directory not found: {image_dir}")

    records: list[ImageRecord] = []
    with metadata_path.open(newline="", encoding="utf-8-sig") as metadata_file:
        reader = csv.DictReader(metadata_file)
        required_columns = {"Image Index", "Finding Labels", "Patient ID"}
        if reader.fieldnames is None or not required_columns.issubset(reader.fieldnames):
            raise ValueError(
                f"{metadata_path} must contain columns {sorted(required_columns)}"
            )
        for row in reader:
            image_path = image_dir / row["Image Index"]
            if not image_path.is_file():
                raise FileNotFoundError(f"Image listed in metadata is missing: {image_path}")
            labels = tuple(row["Finding Labels"].split("|"))
            records.append(
                ImageRecord(
                    path=image_path,
                    patient_id=row["Patient ID"],
                    labels=labels,
                )
            )

    if not records:
        raise ValueError(f"No labeled images found in {metadata_path}")
    label_names = sorted({label for record in records for label in record.labels})
    return records, label_names