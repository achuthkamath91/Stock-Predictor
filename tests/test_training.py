"""Basic tests for the training pipeline."""
import os
from pathlib import Path
import pytest

from train_model import main as train_main

MODEL_FILE = Path(__file__).parent.parent / "models" / "goog_linear_regression.pkl"
DATA_FILE = Path(__file__).parent.parent / "data" / "goog_history.csv"


def test_training_creates_model(tmp_path, monkeypatch):
    # ensure a fresh environment by removing existing files
    if MODEL_FILE.exists():
        MODEL_FILE.unlink()
    if DATA_FILE.exists():
        DATA_FILE.unlink()

    # run training (downloads data if needed)
    train_main()

    assert MODEL_FILE.exists(), "Model file should be created after training"

    # basic sanity: file size is non-zero
    assert MODEL_FILE.stat().st_size > 0


if __name__ == "__main__":
    pytest.main(["-q"])
