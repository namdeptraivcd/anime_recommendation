import yaml
import pandas as pd
import numpy as np
import recommender
from pathlib import Path

from data_utils import load_train_val_test

def load_config(path="config.yaml"):
    with open(path, "r") as f:
        return yaml.safe_load(f)

def find_model_path(model_name, model_dir=Path("saved_models")):
    candidates = [
        model_dir / f"{model_name}.pth",
        model_dir / f"{model_name.lower()}_model.pth",
        model_dir / f"{model_name.lower()}.pth",
    ]
    if model_name in {"MF_svm", "SVM"}:
        candidates.append(model_dir / "mf_best.pth")
    if model_name == "NeuMF":
        candidates.append(model_dir / "neufm.pth")
    for path in candidates:
        if path.exists():
            return path
    tried = ", ".join(str(path) for path in candidates)
    raise FileNotFoundError(f"Missing saved model for {model_name}. Tried: {tried}")

def load_anime_meta(data_dir=Path("processed_data")):
    for name in ("anime_meta.csv", "anime_meta (1).csv", "anime.csv"):
        path = data_dir / name
        if path.exists():
            return pd.read_csv(path)
    raise FileNotFoundError("Missing anime metadata file in processed_data")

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

config = load_config()
model_name = config["recommender"]

path = find_model_path(model_name)
print(f"Loading {model_name} from {path}...")
train_df, _, _ = load_train_val_test()
if model_name in {"GMF", "MF_svm", "SVM"}:
    model = model_map[model_name].load(path, train_df=train_df)
else:
    model = model_map[model_name].load(path)

anime_list = list(model.anime_to_idx.keys())
print(f"Total anime: {len(anime_list)}")

user_id = int(input("Enter user_id: "))

if user_id not in model.user_to_idx:
    print(f"User {user_id} not found in training data.")
else:
    scores = model.predict(user_id, anime_list)
    top_10_indices = np.argsort(scores)[::-1][:10]
    top_10_anime_ids = [anime_list[i] for i in top_10_indices]

    anime_df = load_anime_meta()
    top_anime = anime_df[anime_df["MAL_ID"].isin(top_10_anime_ids)].copy()
    top_anime["order"] = top_anime["MAL_ID"].apply(lambda x: top_10_anime_ids.index(x))
    top_anime = top_anime.sort_values("order")

    print(f"\nTop 10 anime recommendations for user {user_id}:")
    for i, row in enumerate(top_anime.itertuples(), start=1):
        print(f"{i}. {row.Name} (Score: {row.Score})")
