import random
from pathlib import Path

import numpy as np
import yaml

from data_utils import load_train_val_test
import recommender


model_map = {
    "MF_logistic": recommender.MF_logistic,
    "MF_bpr": recommender.MF_bpr,
    "MF_svm": recommender.MF_svm,
    "SVM": recommender.SVM,
    "GMF": recommender.GMF,
    "MLP": recommender.MLP,
    "NeuMF": recommender.NeuMF,
    "NFM": recommender.NFM,
}


def load_config(path="config.yaml"):
    with open(path, "r") as f:
        return yaml.safe_load(f)


if __name__ == "__main__":
    random.seed(42)
    np.random.seed(42)

    config = load_config()
    model_name = config["recommender"]
    model_config = config[model_name]

    train_df, val_df, test_df = load_train_val_test()
    print(f"Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")

    model = model_map[model_name](**model_config)
    model.fit(train_df, val_df)

    Path("saved_models").mkdir(exist_ok=True)
    path = f"saved_models/{model_name}.pth"
    model.save(path)
    print(f"\nTraining completed. Model saved to {path}")
