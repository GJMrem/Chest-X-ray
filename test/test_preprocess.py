import csv

import pytest

from src.preprocess import create_splits, move_images


def test_move_images_creates_processed_split_directories(tmp_path):
    data_dir = tmp_path / "data"
    raw_dir = data_dir / "raw"
    nested_dir = raw_dir / "images_001"
    nested_dir.mkdir(parents=True)
    image_names = {
        "train": "train.png",
        "val": "validation.png",
        "test": "test.png",
    }
    for image_name in image_names.values():
        (nested_dir / image_name).write_bytes(image_name.encode("utf-8"))
    (nested_dir / "notes.txt").write_text("not an image", encoding="utf-8")
    split_paths = {
        "train": raw_dir / "train_list.txt",
        "val": raw_dir / "validation_list.txt",
        "test": raw_dir / "test_list.txt",
    }
    for split, split_path in split_paths.items():
        split_path.write_text(image_names[split] + "\n", encoding="utf-8")
    processed_dir = data_dir / "processed"

    move_images(
        raw_dir,
        processed_dir,
        split_paths["train"],
        split_paths["val"],
        split_paths["test"],
    )

    for split, image_name in image_names.items():
        assert (processed_dir / split / image_name).read_bytes() == image_name.encode(
            "utf-8"
        )
        assert (processed_dir / split / image_name).is_file()
    for split_path in split_paths.values():
        copied_list = processed_dir / split_path.name
        assert copied_list.read_text(encoding="utf-8") == split_path.read_text(
            encoding="utf-8"
        )
    assert not (processed_dir / "train" / "notes.txt").exists()


def test_create_splits_keeps_patient_images_together(tmp_path):
    source_names = [f"image_{index}.png" for index in range(8)]
    raw_dir = tmp_path / "data" / "raw"
    raw_dir.mkdir(parents=True)
    metadata_path = raw_dir / "Data_Entry_2017.csv"
    source_split_path = raw_dir / "train_val_list.txt"
    train_split_path = raw_dir / "train_list.txt"
    validation_split_path = raw_dir / "validation_list.txt"

    with metadata_path.open("w", newline="", encoding="utf-8") as metadata_file:
        writer = csv.DictWriter(
            metadata_file,
            fieldnames=["Image Index", "Patient ID"],
        )
        writer.writeheader()
        for index, image_name in enumerate(source_names):
            writer.writerow(
                {"Image Index": image_name, "Patient ID": f"patient_{index // 2}"}
            )
    source_split_path.write_text("\n".join(source_names) + "\n", encoding="utf-8")

    create_splits(
        metadata_path,
        source_split_path,
        train_split_path,
        validation_split_path,
        validation_fraction=0.25,
        seed=42,
    )

    train_names = set(train_split_path.read_text(encoding="utf-8").splitlines())
    validation_names = set(validation_split_path.read_text(encoding="utf-8").splitlines())
    patient_by_image = {
        f"image_{index}.png": f"patient_{index // 2}" for index in range(8)
    }

    assert train_names.isdisjoint(validation_names)
    assert train_names | validation_names == set(source_names)
    assert {
        patient_by_image[name] for name in train_names
    }.isdisjoint({patient_by_image[name] for name in validation_names})


def test_create_splits_rejects_invalid_validation_fraction(tmp_path):
    with pytest.raises(ValueError, match="between 0 and 1"):
        create_splits(
            tmp_path / "metadata.csv",
            tmp_path / "source.txt",
            tmp_path / "train.txt",
            tmp_path / "validation.txt",
            validation_fraction=1,
        )
