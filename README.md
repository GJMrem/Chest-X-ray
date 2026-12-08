https://www.kaggle.com/datasets/nih-chest-xrays/data

curl -L -o ~/Downloads/data.zip\
  https://www.kaggle.com/api/v1/datasets/download/nih-chest-xrays/data

## Train a diagnosis classifier

The NIH ChestX-ray14 labels are multi-label: one image can have several findings.
Prepare the images and generate reproducible patient-level splits from
`train_val_list.txt`. The official `test_list.txt` is kept separate for final
evaluation:

```bash
uv run python -m src.preprocess
uv run python -m src.train
```

Preprocessing writes `data/raw/train_list.txt` and
`data/raw/validation_list.txt` with an 85/15 patient-level split by default.
Training uses those lists, reports per-finding and macro validation AUROC,
saves the best checkpoint to `models/`, and writes timestamped training metrics
to `logs/` (`--metrics-dir` changes the metrics directory). The checkpoint
predicts the 14 findings plus the `No Finding` label. This model is for
research/education, not clinical diagnosis.

Training displays batch progress bars and logs parameters, epoch metrics,
per-finding AUROC, the best checkpoint, and the JSON metrics file to a local
SQLite MLflow store in `mlflow.db` by default; artifacts are stored locally
under `mlruns/`. Override the tracking backend or experiment with
`--mlflow-tracking-uri` and `--mlflow-experiment`. View runs with
`uv run mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db`.

To rank findings for an image with the saved model:

```bash
uv run python -m src.predict data/interim/00000001_000.png
```

Use `--max-images 12000 --epochs 1` for a quicker, sampled training run; omit
`--max-images` to train on all available images.