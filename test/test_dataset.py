import csv

import pytest
from PIL import Image

from src.dataset import load_records


def test_load_records_reads_labels_and_patient_ids(tmp_path):
    image_dir = tmp_path / "images"
    image_dir.mkdir()
    for image_name in ("one.png", "two.png"):
        Image.new("L", (8, 8)).save(image_dir / image_name)

    metadata_path = tmp_path / "metadata.csv"
    with metadata_path.open("w", newline="", encoding="utf-8-sig") as metadata_file:
        writer = csv.DictWriter(
            metadata_file,
            fieldnames=["Image Index", "Finding Labels", "Patient ID"],
        )
        writer.writeheader()
        writer.writerow(
            {"Image Index": "one.png", "Finding Labels": "Effusion|Mass", "Patient ID": "7"}
        )
        writer.writerow(
            {"Image Index": "two.png", "Finding Labels": "No Finding", "Patient ID": "8"}
        )

    records, label_names = load_records(metadata_path, image_dir)

    assert [record.path.name for record in records] == ["one.png", "two.png"]
    assert records[0].patient_id == "7"
    assert records[0].labels == ("Effusion", "Mass")
    assert label_names == ["Effusion", "Mass", "No Finding"]


def test_load_records_rejects_missing_metadata_columns(tmp_path):
    image_dir = tmp_path / "images"
    image_dir.mkdir()
    metadata_path = tmp_path / "metadata.csv"
    metadata_path.write_text("Image Index,Patient ID\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Finding Labels"):
        load_records(metadata_path, image_dir)


def test_load_records_reports_missing_image(tmp_path):
    image_dir = tmp_path / "images"
    image_dir.mkdir()
    metadata_path = tmp_path / "metadata.csv"
    metadata_path.write_text(
        "Image Index,Finding Labels,Patient ID\nmissing.png,Effusion,7\n",
        encoding="utf-8",
    )

    with pytest.raises(FileNotFoundError, match="missing.png"):
        load_records(metadata_path, image_dir)
