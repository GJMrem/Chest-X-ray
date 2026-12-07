import argparse
import csv
import random
import shutil
from pathlib import Path


IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".gif", ".tif", ".tiff", ".webp"
}


def move_images(
    raw_dir: Path,
    processed_dir: Path,
    train_list_path: Path,
    validation_list_path: Path,
    test_list_path: Path,
) -> None:
    """Hardlink listed images into their processed split directories."""
    image_by_name: dict[str, Path] = {}
    for source in raw_dir.rglob("*"):
        if source.is_file() and source.suffix.lower() in IMAGE_EXTENSIONS:
            if source.name in image_by_name:
                raise ValueError(f"Multiple raw images have the same name: {source.name}")
            image_by_name[source.name] = source

    for split_name, list_path in (
        ("train", train_list_path),
        ("val", validation_list_path),
        ("test", test_list_path),
    ):
        destination_dir = processed_dir / split_name
        destination_dir.mkdir(parents=True, exist_ok=True)
        image_names = [
            line.strip()
            for line in list_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if len(image_names) != len(set(image_names)):
            raise ValueError(f"Split list contains duplicate image names: {list_path}")

        for image_name in image_names:
            if Path(image_name).name != image_name:
                raise ValueError(f"Split list must contain image filenames only: {image_name}")
            try:
                source = image_by_name[image_name]
            except KeyError as error:
                raise FileNotFoundError(f"Image listed in {list_path} not found: {image_name}") from error
            destination = destination_dir / image_name
            if not destination.exists():
                destination.hardlink_to(source)

        shutil.copy2(list_path, processed_dir / list_path.name)


def create_splits(
    metadata_path: Path,
    source_split_path: Path,
    train_split_path: Path,
    validation_split_path: Path,
    validation_fraction: float = 0.15,
    seed: int = 42,
) -> None:
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between 0 and 1")
    if train_split_path.resolve() == validation_split_path.resolve():
        raise ValueError("Training and validation split paths must be different")
    if source_split_path.resolve() in {
        train_split_path.resolve(),
        validation_split_path.resolve(),
    }:
        raise ValueError("Output split paths must not overwrite the source split")

    source_names = [
        line.strip()
        for line in source_split_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not source_names:
        raise ValueError(f"Source split is empty: {source_split_path}")
    if len(source_names) != len(set(source_names)):
        raise ValueError(f"Source split contains duplicate image names: {source_split_path}")

    source_name_set = set(source_names)
    with metadata_path.open(newline="", encoding="utf-8-sig") as metadata_file:
        reader = csv.DictReader(metadata_file)
        required_columns = {"Image Index", "Patient ID"}
        if reader.fieldnames is None or not required_columns.issubset(reader.fieldnames):
            raise ValueError(
                f"{metadata_path} must contain columns {sorted(required_columns)}"
            )
        patient_by_image: dict[str, str] = {}
        for row in reader:
            image_name = row["Image Index"]
            if image_name in source_name_set:
                patient_id = row["Patient ID"]
                if not image_name or not patient_id:
                    raise ValueError(f"Missing image name or patient ID in {metadata_path}")
                if image_name in patient_by_image:
                    raise ValueError(f"Duplicate image entry in {metadata_path}: {image_name}")
                patient_by_image[image_name] = patient_id

    missing_names = set(source_names) - patient_by_image.keys()
    if missing_names:
        examples = ", ".join(sorted(missing_names)[:5])
        raise ValueError(
            f"{len(missing_names)} source-split images are missing from "
            f"{metadata_path}: {examples}"
        )

    patient_ids = sorted({patient_by_image[name] for name in source_names})
    if len(patient_ids) < 2:
        raise ValueError("At least two patients are required to create train/validation splits")

    random.Random(seed).shuffle(patient_ids)
    validation_patient_count = max(
        1,
        min(len(patient_ids) - 1, round(len(patient_ids) * validation_fraction)),
    )
    validation_patients = set(patient_ids[:validation_patient_count])
    train_names = [
        name for name in source_names if patient_by_image[name] not in validation_patients
    ]
    validation_names = [
        name for name in source_names if patient_by_image[name] in validation_patients
    ]

    for split_path, image_names in (
        (train_split_path, train_names),
        (validation_split_path, validation_names),
    ):
        split_path.parent.mkdir(parents=True, exist_ok=True)
        split_path.write_text("\n".join(image_names) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--interim-dir", type=Path, default=Path("data/processed"))
    parser.add_argument(
        "--metadata",
        type=Path,
        default=Path("data/raw/Data_Entry_2017.csv"),
    )
    parser.add_argument(
        "--source-split",
        type=Path,
        default=Path("data/raw/train_list.txt"),
    )
    parser.add_argument(
        "--validation-split",
        type=Path,
        default=Path("data/raw/validation_list.txt"),
    )
    parser.add_argument("--test-list", type=Path, default=Path("data/raw/test_list.txt"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    move_images(
        raw_dir=args.raw_dir,
        processed_dir=args.interim_dir,
        train_list_path=args.source_split,
        validation_list_path=args.validation_split,
        test_list_path=args.test_list,
    )


if __name__ == "__main__":
    main()
