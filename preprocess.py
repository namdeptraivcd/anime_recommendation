import argparse
import json
import os
from pathlib import Path
import numpy as np
import pandas as pd
import yaml


DEFAULT_RATING_PATH = "data/rating_complete.csv"
DEFAULT_ANIME_PATH = "data/anime.csv"
DEFAULT_OUT_DIR = "processed_data"


def load_config(path="config.yaml"):
    if not os.path.exists(path):
        return {}
    with open(path, "r") as f:
        return yaml.safe_load(f) or {}


def filter_by_min_ratings(df,user_col="user_id",item_col="anime_id", min_user_rating=10, min_anime_rating=10, verbose=True):
    df = df.copy()
    iteration = 0

    while True:
        iteration += 1
        before_rows = len(df)
        before_users = df[user_col].nunique()
        before_items = df[item_col].nunique()

        user_counts = df[user_col].value_counts()
        valid_users = user_counts[user_counts >= min_user_rating].index
        df = df[df[user_col].isin(valid_users)]

        item_counts = df[item_col].value_counts()
        valid_items = item_counts[item_counts >= min_anime_rating].index
        df = df[df[item_col].isin(valid_items)]

        after_rows = len(df)
        after_users = df[user_col].nunique()
        after_items = df[item_col].nunique()

        if verbose:
            print(
                f"Iteration {iteration}: "
                f"ratings {before_rows:,} -> {after_rows:,}, "
                f"users {before_users:,} -> {after_users:,}, "
                f"anime {before_items:,} -> {after_items:,}"
            )

        if after_rows == before_rows:
            break

    return df.reset_index(drop=True)


def split_train_val_test(df, train_ratio=0.8, val_ratio=0.1, seed=42):
    rng = np.random.RandomState(seed)
    train_idx, val_idx, test_idx = [], [], []

    for _, group in df.groupby("user_id"):
        idx = group.index.values.copy()
        rng.shuffle(idx)
        n = len(idx)

        n_train = int(np.floor(n * train_ratio))
        n_val = int(np.floor(n * val_ratio))

        n_train = max(1, n_train)
        n_val = max(1, n_val)
        if n_train + n_val >= n:
            n_val = max(0, n - n_train - 1)

        train_idx.extend(idx[:n_train])
        val_idx.extend(idx[n_train:n_train + n_val])
        test_idx.extend(idx[n_train + n_val:])

    return (
        df.loc[train_idx].reset_index(drop=True),
        df.loc[val_idx].reset_index(drop=True),
        df.loc[test_idx].reset_index(drop=True),
    )


def remove_cold_start_eval_rows(train_df, eval_df, split_name="eval"):
    train_users = set(train_df["user_id"])
    train_items = set(train_df["anime_id"])

    before = len(eval_df)
    eval_df = eval_df[
        eval_df["user_id"].isin(train_users)
        & eval_df["anime_id"].isin(train_items)
    ].reset_index(drop=True)

    print(f"Removed cold-start rows from {split_name}: {before - len(eval_df):,}")
    return eval_df


def build_test_sampled_eval_1pos(
    test_df,
    train_df,
    val_df,
    all_anime_ids,
    n_negatives=100,
    seed=42,
):
    """
    For each eligible user, keep exactly 1 positive test item and sample
    n_negatives anime that the user never interacted with in train/val/test.
    """
    rng = np.random.default_rng(seed)
    all_anime_set = set(map(int, all_anime_ids))
    train_users = set(train_df["user_id"])

    user_history = pd.concat([train_df, val_df, test_df], ignore_index=True)
    seen_by_user = user_history.groupby("user_id")["anime_id"].apply(set).to_dict()
    test_pos = test_df[test_df["is_recommended"] == 1]

    rows = []
    skipped_no_train = 0
    skipped_no_neg_pool = 0

    for uid, group in test_pos.groupby("user_id"):
        if uid not in train_users:
            skipped_no_train += 1
            continue

        positive_item = int(rng.choice(group["anime_id"].values))
        seen_items = set(map(int, seen_by_user.get(uid, set())))
        negative_pool = np.array(list(all_anime_set - seen_items), dtype=np.int64)

        if len(negative_pool) < n_negatives:
            skipped_no_neg_pool += 1
            continue

        neg_items = rng.choice(negative_pool, size=n_negatives, replace=False)
        rows.append((int(uid), positive_item, 1))
        rows.extend((int(uid), int(aid), 0) for aid in neg_items)

    print(f"Skipped sampled users without train history: {skipped_no_train:,}")
    print(f"Skipped sampled users with small negative pool: {skipped_no_neg_pool:,}")

    return pd.DataFrame(rows, columns=["user_id", "anime_id", "is_recommended"])


def stratified_sample_test_users(train_df, test_df, n_users=5000, seed=42, n_bins=5):
    train_users = set(train_df["user_id"])
    test_pos_users = set(test_df.loc[test_df["is_recommended"] == 1, "user_id"])
    eligible_users = sorted(train_users & test_pos_users)

    user_activity = train_df.groupby("user_id").size().reset_index(name="n_train_interactions")
    eligible = pd.DataFrame({"user_id": eligible_users})
    eligible = eligible.merge(user_activity, on="user_id", how="inner")

    if len(eligible) <= n_users:
        return eligible["user_id"].to_numpy(dtype=np.int64)

    eligible["activity_bin"] = pd.qcut(
        eligible["n_train_interactions"],
        q=n_bins,
        labels=False,
        duplicates="drop",
    )

    frac = min(1.0, n_users / len(eligible))
    sampled = eligible.groupby("activity_bin", group_keys=False).sample(
        frac=frac,
        random_state=seed,
    )

    if len(sampled) > n_users:
        sampled = sampled.sample(n=n_users, random_state=seed)

    return sampled["user_id"].to_numpy(dtype=np.int64)


def dataset_overview(df):
    n_total = len(df)
    n_users = df["user_id"].nunique()
    n_anime = df["anime_id"].nunique()
    n_pos = int(df["is_recommended"].sum())
    pos_ratio = n_pos / n_total if n_total else 0.0
    sparsity = 1 - n_total / (n_users * n_anime) if n_users and n_anime else 0.0
    return {
        "total_ratings": int(n_total),
        "n_users": int(n_users),
        "n_anime": int(n_anime),
        "positives": n_pos,
        "negatives": int(n_total - n_pos),
        "positive_ratio": round(float(pos_ratio), 4),
        "sparsity": round(float(sparsity), 6),
    }


def split_stats(df):
    return {
        "rows": int(len(df)),
        "users": int(df["user_id"].nunique()),
        "anime": int(df["anime_id"].nunique()),
        "pos_ratio": round(float(df["is_recommended"].mean()), 4) if len(df) else 0.0,
    }


def save_csv(df, path):
    df.to_csv(path, index=False)
    return {
        "rows": int(len(df)),
        "path": str(path),
        "size_mb": round(os.path.getsize(path) / (1024 * 1024), 1),
    }


def parse_args():
    config = load_config()
    parser = argparse.ArgumentParser(description="Preprocess anime recommendation data.")
    parser.add_argument("--rating-path", default=DEFAULT_RATING_PATH)
    parser.add_argument("--anime-path", default=DEFAULT_ANIME_PATH)
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    parser.add_argument("--rating-threshold", type=int, default=config.get("rating_threshold", 8))
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--min-user-ratings", type=int, default=10)
    parser.add_argument("--min-anime-ratings", type=int, default=10)
    parser.add_argument("--n-negatives", type=int, default=config.get("n_negatives", 100))
    parser.add_argument("--full-corpus-n-users", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main():
    args = parse_args()
    np.random.seed(args.seed)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Configuration")
    print(f"  rating_path:         {args.rating_path}")
    print(f"  anime_path:          {args.anime_path}")
    print(f"  out_dir:             {out_dir}")
    print(f"  rating_threshold:    {args.rating_threshold}")
    print(f"  split:               {args.train_ratio}/{args.val_ratio}/{1 - args.train_ratio - args.val_ratio:.2f}")
    print(f"  min_user_ratings:    {args.min_user_ratings}")
    print(f"  min_anime_ratings:   {args.min_anime_ratings}")
    print(f"  n_negatives:         {args.n_negatives}")
    print(f"  full_corpus_n_users: {args.full_corpus_n_users}")
    print(f"  seed:                {args.seed}")

    rating_df = pd.read_csv(args.rating_path)
    anime_df = pd.read_csv(args.anime_path)

    required_cols = {"user_id", "anime_id", "rating"}
    missing = required_cols - set(rating_df.columns)
    if missing:
        raise ValueError(f"Missing columns in rating file: {sorted(missing)}")
    if "MAL_ID" not in anime_df.columns:
        raise ValueError("anime.csv must contain MAL_ID column")

    rating_df = rating_df[["user_id", "anime_id", "rating"]].copy()
    rating_df["user_id"] = rating_df["user_id"].astype(np.int64)
    rating_df["anime_id"] = rating_df["anime_id"].astype(np.int64)
    rating_df["is_recommended"] = (rating_df["rating"] >= args.rating_threshold).astype(np.int8)

    print("\nBefore filtering")
    print(json.dumps(dataset_overview(rating_df), indent=2))

    rating_df = filter_by_min_ratings(
        rating_df,
        min_user_rating=args.min_user_ratings,
        min_anime_rating=args.min_anime_ratings,
        verbose=True,
    )

    print("\nAfter filtering")
    overview = dataset_overview(rating_df)
    print(json.dumps(overview, indent=2))

    train_set, val_set, test_set = split_train_val_test(
        rating_df,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )
    val_set = remove_cold_start_eval_rows(train_set, val_set, "validation")
    test_set = remove_cold_start_eval_rows(train_set, test_set, "test")

    print("\nSplit summary")
    for name, df in [("train", train_set), ("val", val_set), ("test", test_set)]:
        print(f"  {name:<5} rows={len(df):>10,} users={df['user_id'].nunique():>8,} anime={df['anime_id'].nunique():>6,} pos={df['is_recommended'].mean():.2%}")

    all_anime_ids = train_set["anime_id"].unique()
    test_sampled_eval = build_test_sampled_eval_1pos(
        test_df=test_set,
        train_df=train_set,
        val_df=val_set,
        all_anime_ids=all_anime_ids,
        n_negatives=args.n_negatives,
        seed=args.seed,
    )
    test_full_users = stratified_sample_test_users(
        train_df=train_set,
        test_df=test_set,
        n_users=args.full_corpus_n_users,
        seed=args.seed,
    )

    anime_meta = anime_df[anime_df["MAL_ID"].isin(rating_df["anime_id"].unique())].copy()

    print("\nSaving datasets")
    files = {}
    files["rating_complete"] = save_csv(rating_df, out_dir / "rating_complete.csv")
    files["train_set"] = save_csv(train_set, out_dir / "train_set.csv")
    files["val_set"] = save_csv(val_set, out_dir / "val_set.csv")
    files["test_set"] = save_csv(test_set, out_dir / "test_set.csv")
    files["test_sampled_1pos_100neg"] = save_csv(
        test_sampled_eval,
        out_dir / "test_sampled_1pos_100neg.csv",
    )
    files["sampled_test_eval"] = save_csv(test_sampled_eval, out_dir / "sampled_test_eval.csv")

    full_users_csv = out_dir / "test_full_users_5k.csv"
    files["test_full_users_5k_csv"] = save_csv(
        pd.DataFrame({"user_id": test_full_users}),
        full_users_csv,
    )

    full_users_npy = out_dir / "test_full_users_5k.npy"
    np.save(full_users_npy, test_full_users)
    files["test_full_users_5k_npy"] = {
        "rows": int(len(test_full_users)),
        "path": str(full_users_npy),
        "size_mb": round(os.path.getsize(full_users_npy) / (1024 * 1024), 1),
    }

    files["anime_meta"] = save_csv(anime_meta, out_dir / "anime_meta.csv")
    files["anime"] = save_csv(anime_meta, out_dir / "anime.csv")

    stats = {
        "config": {
            "rating_threshold": int(args.rating_threshold),
            "train_ratio": float(args.train_ratio),
            "val_ratio": float(args.val_ratio),
            "test_ratio": round(float(1 - args.train_ratio - args.val_ratio), 4),
            "min_user_ratings": int(args.min_user_ratings),
            "min_anime_ratings": int(args.min_anime_ratings),
            "n_negatives": int(args.n_negatives),
            "full_corpus_n_users": int(args.full_corpus_n_users),
            "seed": int(args.seed),
        },
        "dataset": overview,
        "splits": {
            "train": split_stats(train_set),
            "val": split_stats(val_set),
            "test": split_stats(test_set),
        },
        "eval_sets": {
            "test_sampled_1pos_100neg": {
                "rows": int(len(test_sampled_eval)),
                "users": int(test_sampled_eval["user_id"].nunique()),
                "positives": int(test_sampled_eval["is_recommended"].sum()),
                "negatives": int((test_sampled_eval["is_recommended"] == 0).sum()),
            },
            "test_full_corpus_users": {
                "users": int(len(test_full_users)),
                "candidate_definition": "all train anime not seen by the user in train/validation",
                "positive_definition": "positive anime for the user in test_set",
            },
        },
        "files": files,
    }

    stats_path = out_dir / "data_stats.json"
    with open(stats_path, "w") as f:
        json.dump(stats, f, indent=2)
    files["data_stats"] = {
        "rows": None,
        "path": str(stats_path),
        "size_mb": round(os.path.getsize(stats_path) / (1024 * 1024), 1),
    }

    print(f"\nSaved files to {out_dir}:")
    for name, meta in files.items():
        rows = "" if meta["rows"] is None else f"{meta['rows']:,} rows"
        print(f"  {name:<28} {rows:<16} {meta['size_mb']:.1f} MB")


if __name__ == "__main__":
    main()
