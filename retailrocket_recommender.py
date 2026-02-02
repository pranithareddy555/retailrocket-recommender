import argparse
import os
from typing import Dict, Tuple, List, Set

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD

# Retailrocket event names (dataset uses view/addtocart/transaction)
EVENT_WEIGHTS = {
    "view": 1.0,
    "addtocart": 3.0,
    "transaction": 6.0,
}

# -----------------------------
# Load + clean Retailrocket events.csv
# Expected columns: visitorid, itemid, event, timestamp (transactionid may exist)
# -----------------------------
def load_retailrocket_events(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)

    required = {"visitorid", "itemid", "event", "timestamp"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError("events.csv is missing columns: {}".format(missing))

    df = df.copy()
    df["event"] = df["event"].astype(str).str.lower().str.strip()
    df["timestamp"] = pd.to_numeric(df["timestamp"], errors="coerce")
    df = df.dropna(subset=["visitorid", "itemid", "event", "timestamp"])

    # keep only known events
    df = df[df["event"].isin(EVENT_WEIGHTS.keys())].copy()

    # weights for implicit feedback
    df["weight"] = df["event"].map(EVENT_WEIGHTS).astype(float)

    # cast ids to string for consistent mapping
    df["visitorid"] = df["visitorid"].astype(str)
    df["itemid"] = df["itemid"].astype(str)
    return df


# -----------------------------
# Optional: sample to make it run fast on laptop
# -----------------------------
def sample_users(df: pd.DataFrame, n_users: int, seed: int) -> pd.DataFrame:
    if n_users <= 0:
        return df
    rng = np.random.default_rng(seed)
    users = df["visitorid"].unique()
    if n_users >= len(users):
        return df
    chosen = rng.choice(users, size=n_users, replace=False)
    return df[df["visitorid"].isin(chosen)].copy()


# -----------------------------
# Filter users with too few interactions (important for meaningful evaluation)
# -----------------------------
def filter_min_interactions(df: pd.DataFrame, min_events: int) -> pd.DataFrame:
    if min_events <= 1:
        return df
    counts = df.groupby("visitorid").size()
    keep_users = counts[counts >= min_events].index
    return df[df["visitorid"].isin(keep_users)].copy()


# -----------------------------
# Train/test split: last event per user held out (by timestamp)
# -----------------------------
def train_test_split_last_item(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    df_sorted = df.sort_values(["visitorid", "timestamp"]).copy()
    last = df_sorted.groupby("visitorid").tail(1)
    test_df = last[["visitorid", "itemid", "timestamp", "event"]].copy()
    train_df = df_sorted.drop(index=last.index)
    return train_df, test_df


# -----------------------------
# Build user-item matrix from TRAIN
# -----------------------------
def make_mappings(train_df: pd.DataFrame) -> Tuple[Dict[str, int], np.ndarray, Dict[str, int], np.ndarray]:
    users = np.array(sorted(train_df["visitorid"].unique()))
    items = np.array(sorted(train_df["itemid"].unique()))

    user_to_idx = {u: i for i, u in enumerate(users)}
    item_to_idx = {it: j for j, it in enumerate(items)}
    return user_to_idx, users, item_to_idx, items


def build_user_item_matrix(
    train_df: pd.DataFrame,
    user_to_idx: Dict[str, int],
    item_to_idx: Dict[str, int],
    n_users: int,
    n_items: int
) -> csr_matrix:
    g = train_df.groupby(["visitorid", "itemid"], as_index=False)["weight"].sum()

    ui = g["visitorid"].map(user_to_idx).to_numpy()
    ii = g["itemid"].map(item_to_idx).to_numpy()
    vv = g["weight"].to_numpy(dtype=float)

    return csr_matrix((vv, (ui, ii)), shape=(n_users, n_items))


# -----------------------------
# Models: popularity + CF (SVD)
# -----------------------------
def popularity_rank(train_df: pd.DataFrame) -> pd.Series:
    pop = train_df.groupby("itemid")["weight"].sum().sort_values(ascending=False)
    return pop


def train_svd(train_mat: csr_matrix, n_components: int, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    n_components = int(n_components)
    n_components = max(2, min(n_components, min(train_mat.shape) - 1))
    svd = TruncatedSVD(n_components=n_components, random_state=seed)
    user_factors = svd.fit_transform(train_mat)      # (users, k)
    item_factors = svd.components_.T                 # (items, k)
    return user_factors, item_factors


def recommend_svd(
    user_idx: int,
    user_factors: np.ndarray,
    item_factors: np.ndarray,
    train_mat: csr_matrix,
    topn: int
) -> np.ndarray:
    scores = user_factors[user_idx] @ item_factors.T

    # remove seen items
    seen = train_mat[user_idx].indices
    scores[seen] = -np.inf

    top = np.argpartition(scores, -topn)[-topn:]
    top = top[np.argsort(scores[top])[::-1]]
    return top


def recommend_popularity(pop: pd.Series, seen_items: Set[str], topn: int) -> List[str]:
    recs = []
    for it in pop.index:
        if it not in seen_items:
            recs.append(it)
        if len(recs) >= topn:
            break
    return recs


# -----------------------------
# Evaluation: precision@K (1 held-out item per user)
# -----------------------------
def precision_at_k(recs: List[str], truth: Set[str], k: int) -> float:
    if k <= 0:
        return 0.0
    if not truth:
        return float("nan")
    hits = sum(1 for x in recs[:k] if x in truth)
    return hits / float(k)


def evaluate_precision_at_k(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    user_to_idx: Dict[str, int],
    idx_to_item: np.ndarray,
    train_mat: csr_matrix,
    user_factors: np.ndarray,
    item_factors: np.ndarray,
    k: int
) -> Tuple[float, float, float]:
    pop = popularity_rank(train_df)

    train_seen = train_df.groupby("visitorid")["itemid"].apply(set).to_dict()
    test_truth = test_df.groupby("visitorid")["itemid"].apply(set).to_dict()

    pop_scores = []
    svd_scores = []

    for u, truth in test_truth.items():
        if u not in user_to_idx:
            continue
        seen = train_seen.get(u, set())

        pop_recs = recommend_popularity(pop, seen, k)
        pop_scores.append(precision_at_k(pop_recs, truth, k))

        ui = user_to_idx[u]
        top_idx = recommend_svd(ui, user_factors, item_factors, train_mat, k)
        svd_recs = [idx_to_item[j] for j in top_idx]
        svd_scores.append(precision_at_k(svd_recs, truth, k))

    pop_mean = float(np.nanmean(pop_scores)) if pop_scores else 0.0
    svd_mean = float(np.nanmean(svd_scores)) if svd_scores else 0.0

    improvement = 0.0
    if pop_mean > 0:
        improvement = (svd_mean - pop_mean) / pop_mean * 100.0
    return pop_mean, svd_mean, improvement


# -----------------------------
# Batch scoring: save recommendations for all users
# -----------------------------
def batch_score(
    idx_to_user: np.ndarray,
    idx_to_item: np.ndarray,
    train_mat: csr_matrix,
    user_factors: np.ndarray,
    item_factors: np.ndarray,
    topn: int
) -> pd.DataFrame:
    rows = []
    for u_idx, user_id in enumerate(idx_to_user):
        top_idx = recommend_svd(u_idx, user_factors, item_factors, train_mat, topn)
        rec_items = [idx_to_item[j] for j in top_idx]
        rows.append({"visitorid": user_id, "recommendations": ",".join(rec_items)})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description="Retailrocket implicit-feedback recommender (SVD) + evaluation")
    ap.add_argument("--data", type=str, default="data/events.csv", help="Path to Retailrocket events.csv")
    ap.add_argument("--topn", type=int, default=10, help="Top-N recommendations")
    ap.add_argument("--n-components", type=int, default=50, help="SVD latent factors (e.g., 30-100)")
    ap.add_argument("--sample-users", type=int, default=5000, help="0 = use all users (slow).")
    ap.add_argument("--min-events", type=int, default=5, help="Keep users with at least this many events.")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=str, default="recommendations.csv")
    args = ap.parse_args()

    if not os.path.exists(args.data):
        raise FileNotFoundError("Could not find {}. Put Retailrocket events.csv there.".format(args.data))

    print("Loading events...")
    df = load_retailrocket_events(args.data)
    print("Rows={}, Users={}, Items={}".format(len(df), df["visitorid"].nunique(), df["itemid"].nunique()))

    # sample users for speed
    df = sample_users(df, args.sample_users, args.seed)
    print("After sampling: Rows={}, Users={}, Items={}".format(
        len(df), df["visitorid"].nunique(), df["itemid"].nunique()
    ))

    # filter out users with very few interactions
    df = filter_min_interactions(df, args.min_events)
    print("After min-events filter: Rows={}, Users={}, Items={}".format(
        len(df), df["visitorid"].nunique(), df["itemid"].nunique()
    ))

    if df["visitorid"].nunique() < 50:
        print("⚠️ Too few users after filtering. Try lowering --min-events or increasing --sample-users.")
        return

    print("Train/test split (last interaction per user held out)...")
    train_df, test_df = train_test_split_last_item(df)
    print("Train rows={}, Test users={}".format(len(train_df), test_df["visitorid"].nunique()))

    # Build mappings/matrix from TRAIN
    user_to_idx, idx_to_user, item_to_idx, idx_to_item = make_mappings(train_df)
    train_mat = build_user_item_matrix(train_df, user_to_idx, item_to_idx, len(idx_to_user), len(idx_to_item))

    print("Training collaborative filtering model (TruncatedSVD)...")
    user_factors, item_factors = train_svd(train_mat, args.n_components, args.seed)

    print("Evaluating precision@{} vs popularity baseline...".format(args.topn))
    pop_p, svd_p, imp = evaluate_precision_at_k(
        train_df, test_df, user_to_idx, idx_to_item, train_mat, user_factors, item_factors, args.topn
    )
    print("Popularity precision@{}: {:.4f}".format(args.topn, pop_p))
    print("CF(SVD)   precision@{}: {:.4f}".format(args.topn, svd_p))
    if pop_p > 0:
        print("Improvement: {:.1f}%".format(imp))
    else:
        print("Improvement: N/A (baseline was 0)")

    print("Batch scoring...")
    recs = batch_score(idx_to_user, idx_to_item, train_mat, user_factors, item_factors, args.topn)
    recs.to_csv(args.out, index=False)
    print("Saved:", args.out)


if __name__ == "__main__":
    main()
