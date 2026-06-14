import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


PROCESSED_DIR = Path("processed_data")


def load_config(path="config.yaml"):
    with open(path, "r") as f:
        return yaml.safe_load(f)


def read_processed_csv(*names, data_dir=PROCESSED_DIR):
    data_dir = Path(data_dir)
    for name in names:
        path = data_dir / name
        if path.exists():
            return pd.read_csv(path)
    raise FileNotFoundError(f"Missing processed data file. Tried: {', '.join(names)}")


def load_base_data(data_dir=PROCESSED_DIR):
    train_df = read_processed_csv("train_set.csv", "train_set (1).csv", data_dir=data_dir)
    val_df = read_processed_csv("val_set.csv", "val_set (1).csv", data_dir=data_dir)
    test_df = read_processed_csv("test_set.csv", "test_set (1).csv", data_dir=data_dir)
    return train_df, val_df, test_df


def load_sampled_ranking(data_dir=PROCESSED_DIR):
    return read_processed_csv(
        "test_sampled_1pos_100neg.csv",
        "sampled_test_eval.csv",
        data_dir=data_dir,
    )


def load_full_corpus_user_ids(data_dir=PROCESSED_DIR):
    return read_processed_csv("test_full_users_5k.csv", data_dir=data_dir)["user_id"].to_numpy()


def normalize_k_list(k_list):
    if isinstance(k_list, int):
        k_list = [k_list]
    return sorted({int(k) for k in (k_list or [10])})


def ndcg_at_k(top_labels, k, n_positives):
    ranked = np.asarray(top_labels, dtype=np.float32)[:k]
    if ranked.size == 0:
        return 0.0
    dcg = np.sum(ranked / np.log2(np.arange(2, ranked.size + 2)))
    ideal_hits = min(int(n_positives), k)
    if ideal_hits <= 0:
        return 0.0
    idcg = np.sum(np.ones(ideal_hits, dtype=np.float32) / np.log2(np.arange(2, ideal_hits + 2)))
    return float(dcg / idcg) if idcg > 0 else 0.0


def hitrate_at_k(top_labels, k):
    return float(np.sum(top_labels[:k]) > 0)


def recall_at_k(top_labels, k, n_positives):
    if n_positives <= 0:
        return 0.0
    return float(np.sum(top_labels[:k]) / n_positives)


def mrr_at_k(top_labels, k):
    positive_positions = np.flatnonzero(np.asarray(top_labels)[:k] > 0)
    if len(positive_positions) == 0:
        return 0.0
    return float(1.0 / (positive_positions[0] + 1))


def precision_at_k(top_labels, k):
    if k <= 0:
        return 0.0
    return float(np.sum(top_labels[:k]) / k)


def build_seen_items(train_df):
    return train_df.groupby("user_id")["anime_id"].apply(lambda x: set(map(int, x))).to_dict()


def build_test_positives(test_df):
    positive_df = test_df[test_df["is_recommended"] == 1]
    return positive_df.groupby("user_id")["anime_id"].apply(lambda x: set(map(int, x))).to_dict()


def model_catalog(model, train_df):
    if getattr(model, "anime_to_idx", None):
        return np.array(sorted(map(int, model.anime_to_idx.keys())), dtype=np.int64)
    return np.array(sorted(map(int, train_df["anime_id"].unique())), dtype=np.int64)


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


def get_model_map():
    import recommender

    return {
        "MF_logistic": recommender.MF_logistic,
        "MF_bpr": recommender.MF_bpr,
        "MF_svm": recommender.MF_svm,
        "SVM": recommender.SVM,
        "GMF": recommender.GMF,
        "MLP": recommender.MLP,
        "NeuMF": recommender.NeuMF,
        "NFM": recommender.NFM,
    }


def load_model_for_evaluation(model_name, model_path, train_df):
    model_class = get_model_map()[model_name]
    if model_name in {"GMF", "MF_svm", "SVM"}:
        print("Checkpoint has no user/anime mapping; rebuilding mappings from train data...")
        return model_class.load(model_path, train_df=train_df)
    return model_class.load(model_path)


def score_pairs(model, user_ids, item_ids, batch_size=262_144):
    import torch

    user_ids = np.asarray(user_ids)
    item_ids = np.asarray(item_ids)
    scores = np.full(len(user_ids), 0.49, dtype=np.float32)

    model.eval()
    with torch.no_grad():
        for start in range(0, len(user_ids), batch_size):
            end = start + batch_size
            batch_users = pd.Series(user_ids[start:end]).map(model.user_to_idx).to_numpy()
            batch_items = pd.Series(item_ids[start:end]).map(model.anime_to_idx).to_numpy()
            valid = pd.notna(batch_users) & pd.notna(batch_items)
            if not valid.any():
                continue

            users = torch.tensor(batch_users[valid].astype(np.int64), dtype=torch.long, device=model.device)
            items = torch.tensor(batch_items[valid].astype(np.int64), dtype=torch.long, device=model.device)
            batch_scores = model(users, items).detach().cpu().numpy().astype(np.float32)
            score_view = scores[start:end]
            score_view[valid] = batch_scores
    return scores


def top_indices(scores, top_n):
    if len(scores) <= top_n:
        return np.argsort(-scores)
    top = np.argpartition(-scores, top_n - 1)[:top_n]
    return top[np.argsort(-scores[top])]


def empty_metric_lists(k_list):
    metrics = {}
    for k in k_list:
        metrics[f"HitRate@{k}"] = []
        metrics[f"NDCG@{k}"] = []
        metrics[f"Recall@{k}"] = []
        metrics[f"Precision@{k}"] = []
        metrics[f"MRR@{k}"] = []
    return metrics


def summarize_metrics(metric_lists, recommended_items, catalog_size):
    metrics = {name: float(np.mean(values)) if values else 0.0 for name, values in metric_lists.items()}
    for k, items in recommended_items.items():
        metrics[f"ItemCoverage@{k}"] = float(len(items) / catalog_size) if catalog_size else 0.0
    return metrics


def add_user_metrics(metric_lists, recommended_items, top_items, top_labels, k_list, n_positives):
    for k in k_list:
        recommended_items[k].update(map(int, top_items[:k]))
        metric_lists[f"HitRate@{k}"].append(hitrate_at_k(top_labels, k))
        metric_lists[f"NDCG@{k}"].append(ndcg_at_k(top_labels, k, n_positives))
        metric_lists[f"Recall@{k}"].append(recall_at_k(top_labels, k, n_positives))
        metric_lists[f"Precision@{k}"].append(precision_at_k(top_labels, k))
        metric_lists[f"MRR@{k}"].append(mrr_at_k(top_labels, k))


def evaluate_sampled_ranking(model, sampled_ranking_df, k_list, score_batch_size=262_144, max_users=None, progress_every=25_000):
    print(f"Evaluating sampled_ranking (top-{', '.join(map(str, k_list))})...")
    if max_users is not None:
        keep_users = sampled_ranking_df["user_id"].drop_duplicates().head(max_users)
        sampled_ranking_df = sampled_ranking_df[sampled_ranking_df["user_id"].isin(keep_users)]

    metric_lists = empty_metric_lists(k_list)
    recommended_items = {k: set() for k in k_list}
    catalog_size = sampled_ranking_df["anime_id"].nunique()
    max_k = max(k_list)

    sampled_ranking_df = sampled_ranking_df.copy()
    sampled_ranking_df["score"] = score_pairs(
        model,
        sampled_ranking_df["user_id"].to_numpy(),
        sampled_ranking_df["anime_id"].to_numpy(),
        batch_size=score_batch_size,
    )

    for i, (user_id, group) in enumerate(sampled_ranking_df.groupby("user_id", sort=False), start=1):
        items = group["anime_id"].to_numpy(dtype=np.int64)
        labels = group["is_recommended"].to_numpy(dtype=np.int8)
        scores = group["score"].to_numpy(dtype=np.float32)
        order = top_indices(scores, min(max_k, len(scores)))
        n_positives = int(labels.sum())
        add_user_metrics(metric_lists, recommended_items, items[order], labels[order], k_list, n_positives)

        if progress_every and i % progress_every == 0:
            print(f"  sampled_ranking users: {i:,}/{sampled_ranking_df['user_id'].nunique():,}")

    metrics = summarize_metrics(metric_lists, recommended_items, catalog_size)
    metrics["n_eval_users"] = int(sampled_ranking_df["user_id"].nunique())
    metrics["n_candidate_items"] = int(catalog_size)
    return metrics


def evaluate_full_corpus(
    model,
    full_corpus_user_ids,
    seen_items_by_user,
    positive_items_by_user,
    catalog_item_ids,
    k_list,
    score_batch_size=262_144,
    max_users=None,
    progress_every=500,
):
    print(f"Evaluating test full corpus (top-{', '.join(map(str, k_list))})...")
    if max_users is not None:
        full_corpus_user_ids = full_corpus_user_ids[:max_users]

    metric_lists = empty_metric_lists(k_list)
    recommended_items = {k: set() for k in k_list}
    max_k = max(k_list)

    evaluated_users = 0
    skipped_no_positive = 0
    skipped_no_candidate = 0

    for user_id in map(int, full_corpus_user_ids):
        positives = positive_items_by_user.get(user_id, set())
        if not positives:
            skipped_no_positive += 1
            continue

        seen = seen_items_by_user.get(user_id, set())
        candidates = catalog_item_ids
        if seen:
            candidates = catalog_item_ids[~np.isin(catalog_item_ids, np.fromiter(seen, dtype=np.int64))]
        if len(candidates) == 0:
            skipped_no_candidate += 1
            continue

        scores = score_pairs(
            model,
            np.full(len(candidates), user_id, dtype=np.int64),
            candidates,
            batch_size=score_batch_size,
        )
        order = top_indices(scores, min(max_k, len(scores)))
        top_items = candidates[order]
        top_labels = np.fromiter((int(item) in positives for item in top_items), dtype=np.int8)
        add_user_metrics(metric_lists, recommended_items, top_items, top_labels, k_list, len(positives))
        evaluated_users += 1

        if progress_every and evaluated_users % progress_every == 0:
            print(f"  full_corpus users: {evaluated_users:,}/{len(full_corpus_user_ids):,}")

    metrics = summarize_metrics(metric_lists, recommended_items, len(catalog_item_ids))
    metrics["n_eval_users"] = int(evaluated_users)
    metrics["n_candidate_items"] = int(len(catalog_item_ids))
    metrics["n_skipped_no_positive"] = int(skipped_no_positive)
    metrics["n_skipped_no_candidate"] = int(skipped_no_candidate)
    return metrics


def print_metrics(title, metrics):
    print(f"\n--- {title} ---")
    for name, value in metrics.items():
        if isinstance(value, float):
            print(f"{name}: {value:.4f}")
        else:
            print(f"{name}: {value}")


def parse_args():
    config = load_config()
    parser = argparse.ArgumentParser(description="Evaluate a saved recommender model.")
    parser.add_argument("--eval", choices=["sampled", "full", "both"], default="both")
    parser.add_argument("--model", default=config["recommender"])
    parser.add_argument("--data-dir", default=str(PROCESSED_DIR))
    parser.add_argument("--k-list", nargs="+", type=int, default=config.get("k_list", [10]))
    parser.add_argument("--score-batch-size", type=int, default=262_144)
    parser.add_argument("--max-sampled-users", type=int, default=None)
    parser.add_argument("--max-full-users", type=int, default=None)
    parser.add_argument("--progress-every", type=int, default=25_000)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    data_dir = Path(args.data_dir)
    model_name = args.model
    k_list = normalize_k_list(args.k_list)

    train_df, val_df, test_df = load_base_data(data_dir)

    print(f"Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")

    model_path = find_model_path(model_name)
    print(f"Loading {model_name} from {model_path}...")
    model = load_model_for_evaluation(model_name, model_path, train_df)

    if args.eval in ("sampled", "both"):
        sampled_ranking_df = load_sampled_ranking(data_dir)
        print(f"Sampled ranking rows: {len(sampled_ranking_df)}, users: {sampled_ranking_df['user_id'].nunique()}")
        sampled_metrics = evaluate_sampled_ranking(
            model,
            sampled_ranking_df,
            k_list,
            score_batch_size=args.score_batch_size,
            max_users=args.max_sampled_users,
            progress_every=args.progress_every,
        )
        print_metrics("sampled_ranking", sampled_metrics)

    if args.eval in ("full", "both"):
        full_corpus_user_ids = load_full_corpus_user_ids(data_dir)
        print(f"Full-corpus users: {len(full_corpus_user_ids)}")
        seen_items_by_user = build_seen_items(train_df)
        positive_items_by_user = build_test_positives(test_df)
        catalog_item_ids = model_catalog(model, train_df)
        full_metrics = evaluate_full_corpus(
            model,
            full_corpus_user_ids,
            seen_items_by_user,
            positive_items_by_user,
            catalog_item_ids,
            k_list,
            score_batch_size=args.score_batch_size,
            max_users=args.max_full_users,
            progress_every=max(1, args.progress_every // 50),
        )
        print_metrics("test full corpus", full_metrics)
