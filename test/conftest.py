import pytest
from pathlib import Path
import os
from dotenv import load_dotenv

load_dotenv()
@pytest.fixture(scope="session")
def data_root():
    # Point this to your Kaggle download root.
    return Path(os.getenv("PROJECT_DIR")) / "data"