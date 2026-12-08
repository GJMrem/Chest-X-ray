from pathlib import Path
import pytest
import pandas as pd

@pytest.fixture(scope="session")
def processed_dir(data_root):
    return Path(data_root) / "processed"

@pytest.fixture(scope="session")
def image_paths(processed_dir):
    # Images are grouped into train, val, and test directories.
    return sorted(
        image_path
        for split in ("train", "val", "test")
        for image_path in (processed_dir / split).glob("*.png")
    )

@pytest.fixture(scope="session")
def labels_df(data_root):
    return pd.read_csv(Path(data_root) / "raw" / "Data_Entry_2017.csv")

class TestImageCSVAlignment:
    def test_every_image_has_a_label_row(self, image_paths, labels_df):
        csv_names = set(labels_df["Image Index"])
        image_names = {p.name for p in image_paths}
        orphans = image_names - csv_names
        assert not orphans, (
            f"{len(orphans)} images without a CSV row. Examples: {list(orphans)[:5]}"
        )

    def test_every_label_row_has_an_image(self, image_paths, labels_df):
        image_names = {p.name for p in image_paths}
        csv_names = set(labels_df["Image Index"])
        missing = csv_names - image_names
        assert not missing, (
            f"{len(missing)} CSV rows without an image file. "
            f"Examples: {list(missing)[:5]}"
        )