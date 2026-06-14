from pathlib import Path

import numpy as np
import pandas as pd


PROCESSED_DIR = Path("processed_data")


def _read_csv(path):
    if not path.exists():
        raise FileNotFoundError(f"Missing processed data file: {path}. Run preprocess/preprocess.py first.")
    return pd.read_csv(path)


def _read_first_existing(data_dir, *names):
    for name in names:
        path = data_dir / name
        if path.exists():
            return pd.read_csv(path)
    tried = ", ".join(str(data_dir / name) for name in names)
    raise FileNotFoundError(f"Missing processed data file. Tried: {tried}")


def load_train_val_test(data_dir=PROCESSED_DIR):
    data_dir = Path(data_dir)
    return (
        _read_first_existing(data_dir, "train_set.csv", "train_set (1).csv"),
        _read_first_existing(data_dir, "val_set.csv", "val_set (1).csv"),
        _read_first_existing(data_dir, "test_set.csv", "test_set (1).csv"),
    )


def load_sampled_test(data_dir=PROCESSED_DIR):
    data_dir = Path(data_dir)
    return _read_first_existing(data_dir, "test_sampled_1pos_100neg.csv", "sampled_test_eval.csv")


def load_full_corpus_users(data_dir=PROCESSED_DIR):
    data_dir = Path(data_dir)
    npy_path = data_dir / "test_full_users_5k.npy"
    csv_path = data_dir / "test_full_users_5k.csv"

    if npy_path.exists():
        return np.load(npy_path, allow_pickle=True).astype(np.int64)
    if csv_path.exists():
        return _read_csv(csv_path)["user_id"].to_numpy(dtype=np.int64)
    raise FileNotFoundError(f"Missing full-corpus users file: {npy_path} or {csv_path}. Run preprocess/preprocess.py first.")
