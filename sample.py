import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


PROCESSED_DIR = Path("processed_data")


def read_processed_csv(*names, data_dir=PROCESSED_DIR):
    data_dir = Path(data_dir)
    for name in names:
        path = data_dir / name
        if path.exists():
            return pd.read_csv(path)
    raise FileNotFoundError(f"Missing processed data file. Tried: {', '.join(names)}")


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


def load_model(model_name, model_path, train_df):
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
    model_class = model_map[model_name]
    if model_name in {"GMF", "MF_svm", "SVM"}:
        print("Checkpoint has no user/anime mapping; rebuilding mappings from train data...")
        return model_class.load(model_path, train_df=train_df)
    return model_class.load(model_path)


def load_config(path="config.yaml"):
    with open(path, "r") as f:
        return yaml.safe_load(f)


def load_train_history(data_dir):
    train_df = read_processed_csv("train_set.csv", "train_set (1).csv", data_dir=data_dir)
    val_df = read_processed_csv("val_set.csv", "val_set (1).csv", data_dir=data_dir)
    return train_df, val_df


def load_anime_meta(data_dir):
    for name in ("anime_meta.csv", "anime_meta (1).csv", "anime.csv"):
        path = data_dir / name
        if path.exists():
            return pd.read_csv(path)
    return None


def seen_items_for_user(user_id, train_df, val_df):
    history_df = pd.concat([train_df, val_df], ignore_index=True)
    seen = history_df.loc[history_df["user_id"] == user_id, "anime_id"]
    return set(map(int, seen.to_numpy()))


def pick_candidates(user_id, model, train_df, val_df, include_seen=False, max_candidates=None, seed=42):
    if getattr(model, "anime_to_idx", None):
        candidate_items = np.array(sorted(map(int, model.anime_to_idx.keys())), dtype=np.int64)
    else:
        candidate_items = np.array(sorted(map(int, train_df["anime_id"].unique())), dtype=np.int64)
    if not include_seen:
        seen_items = seen_items_for_user(user_id, train_df, val_df)
        if seen_items:
            candidate_items = candidate_items[~np.isin(candidate_items, np.fromiter(seen_items, dtype=np.int64))]

    if max_candidates is not None and len(candidate_items) > max_candidates:
        rng = np.random.default_rng(seed)
        candidate_items = rng.choice(candidate_items, size=max_candidates, replace=False)

    return np.asarray(candidate_items, dtype=np.int64)


def recommend(model, user_id, candidate_items, top_n):
    if len(candidate_items) == 0:
        return pd.DataFrame(columns=["rank", "anime_id", "score"])

    scores = np.asarray(model.predict(user_id, candidate_items.tolist()), dtype=np.float32)
    order = np.argsort(-scores)[:top_n]
    return pd.DataFrame(
        {
            "rank": np.arange(1, len(order) + 1),
            "anime_id": candidate_items[order],
            "score": scores[order],
        }
    )


def attach_anime_info(recommendations, anime_meta):
    if anime_meta is None or recommendations.empty or "MAL_ID" not in anime_meta.columns:
        return recommendations

    keep_cols = [col for col in ["MAL_ID", "Name", "English name", "Score", "Genres", "Type", "Episodes"] if col in anime_meta.columns]
    meta = anime_meta[keep_cols].rename(columns={"MAL_ID": "anime_id"})
    return recommendations.merge(meta, on="anime_id", how="left")


def parse_args():
    config = load_config()
    parser = argparse.ArgumentParser(description="Run inference from a saved recommender model.")
    parser.add_argument("--user-id", type=int, required=True)
    parser.add_argument("--model", default=config["recommender"])
    parser.add_argument("--model-path", default=None)
    parser.add_argument("--data-dir", default=str(PROCESSED_DIR))
    parser.add_argument("--top-n", type=int, default=10)
    parser.add_argument("--include-seen", action="store_true")
    parser.add_argument("--max-candidates", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    data_dir = Path(args.data_dir)
    train_df, val_df = load_train_history(data_dir)

    model_path = Path(args.model_path) if args.model_path else find_model_path(args.model)
    model = load_model(args.model, model_path, train_df)

    candidate_items = pick_candidates(
        user_id=args.user_id,
        model=model,
        train_df=train_df,
        val_df=val_df,
        include_seen=args.include_seen,
        max_candidates=args.max_candidates,
        seed=args.seed,
    )
    recommendations = recommend(model, args.user_id, candidate_items, args.top_n)
    recommendations = attach_anime_info(recommendations, load_anime_meta(data_dir))

    print(f"Model: {args.model} ({model_path})")
    print(f"User: {args.user_id}")
    print(f"Candidates scored: {len(candidate_items):,}")
    print(recommendations.to_string(index=False))

    if args.output:
        output_path = Path(args.output)
        recommendations.to_csv(output_path, index=False)
        print(f"Saved recommendations to {output_path}")


if __name__ == "__main__":
    main()
