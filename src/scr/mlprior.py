"""Person-level ML prior for shrinkage (PROTOCOL v1.7 §7c, secondary arm H3). CPU only, no LLM.

A model learns P(YES | 14 decoded demographics, log regular price) from real answers on OTHER products, then
m0(S, j) = mean predicted probability over the n persons of the real sample S for product j. The estimate is the
Beta shrinkage (sum y + k * m0) / (n + k), k tuned per n on dev on the same grid as shrink_k.

Training data never touches the held-out test stage, and every prediction is out-of-person AND out-of-product:
* dev stage: dev_frame persons x the OTHER nine dev products, 5-fold by person (a person's prediction comes from a
  model fitted without that person; dev_truth is never used);
* test stage: dev_frame + dev_truth persons x the ten dev products (fit once; test persons are unseen; only
  test-product prices are read).
The H3 reference (dev-prior shrinkage on the same k grid) uses the same people: dev_frame x the other nine dev
products on dev, dev_frame + dev_truth x the ten dev products on test (`dev_prior_equal`).
Product category is not a feature: no test category occurs among the dev products (fixed from the lock's product
list, before any test outcome is read).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

KINDS = ("xgb", "logit")
FIELDS_ORDER = None          # profile columns are used in ctx.profiles order
XGB_PARAMS = dict(n_estimators=200, max_depth=3, learning_rate=0.05, subsample=1.0, colsample_bytree=1.0,
                  min_child_weight=1.0, reg_lambda=1.0, tree_method="hist", n_jobs=1, eval_metric="logloss")


N_FOLDS = 5


def person_matrix(profiles: pd.DataFrame, options: dict[str, list[str]], pids) -> pd.DataFrame:
    """One-hot of the decoded demographics with a FIXED column set (allowed values), so train and predict align."""
    cols = {}
    sub = profiles.loc[list(pids)]
    missing = [f for f in profiles.columns if not options.get(f)]
    if missing:
        raise ValueError(f"ML prior: no allowed values for profile fields {missing}")
    for f in profiles.columns:
        for v in options[f]:
            cols[f"{f}={v}"] = (sub[f] == v).to_numpy(float)
    return pd.DataFrame(cols, index=list(pids))


def _design(P: pd.DataFrame, pids, items, log_price: dict[int, float]) -> np.ndarray:
    return np.column_stack([P.loc[list(pids)].to_numpy(float), np.array([log_price[j] for j in items], float)])


def _fit(kind: str, X: np.ndarray, y: np.ndarray, seed: int):
    if kind == "xgb":
        from xgboost import XGBClassifier
        m = XGBClassifier(random_state=seed, **XGB_PARAMS)
    elif kind == "logit":
        from sklearn.linear_model import LogisticRegression
        m = LogisticRegression(max_iter=5000)        # default L2 penalty, strength 1 (fixed in advance)
    else:
        raise ValueError(kind)
    if len(np.unique(y)) < 2:
        raise ValueError("ML prior: training answers have one class only")
    return m.fit(X, y)


def predictions(train: pd.DataFrame, profiles: pd.DataFrame, options: dict, predict_pids, target_items,
                regular_price: dict[int, float], kind: str, seed: int) -> dict[tuple[str, int], float]:
    """train: long frame pid, item, y (outcomes the guard allowed). Returns {(pid, item): P(YES)} for every
    predict pid and target item. Raises on missing prices or a missing training answer column."""
    tr = train.dropna(subset=["y"])
    if tr.empty:
        raise ValueError("ML prior: empty training set")
    need = set(tr["item"]) | set(target_items)
    miss = [j for j in need if j not in regular_price or not np.isfinite(regular_price[j]) or regular_price[j] <= 0]
    if miss:
        raise ValueError(f"ML prior: no regular price for items {sorted(miss)}")
    lp = {j: float(np.log(regular_price[j])) for j in need}
    pids_all = sorted(set(tr["pid"]) | set(predict_pids))
    P = person_matrix(profiles, options, pids_all)
    X = _design(P, tr["pid"].tolist(), tr["item"].tolist(), lp)
    model = _fit(kind, X, tr["y"].to_numpy(int), seed)
    out = {}
    pp = sorted(set(predict_pids))
    for j in target_items:
        prob = model.predict_proba(_design(P, pp, [j] * len(pp), lp))[:, 1]
        out.update({(p, int(j)): float(v) for p, v in zip(pp, prob)})
    return out


def fold_of(pid: str, seed: int) -> int:
    from .utils import derive_seed
    return derive_seed(seed, "fold", pid) % N_FOLDS


def training_rows(ctx, role: str) -> pd.DataFrame:
    dev_items = [int(j) for j in ctx.lock["products"]["dev_products"]]
    roles = {"dev": {"dev_frame"}, "test": {"dev_frame", "dev_truth"}}[role]
    yl = ctx.guard.outcomes(ctx.y_long, roles, set(dev_items))
    return yl[yl["pid"].isin(ctx.codes_complete)].dropna(subset=["y"])


def dev_prior_equal(ctx, role: str, items: list[int]) -> dict[int, float]:
    """H3 reference prior on the SAME training people as the ML prior: mean rate over the other nine dev products
    (dev) or the ten dev products (test); equal-weight mean of product rates."""
    rate = training_rows(ctx, role).groupby("item")["y"].mean()
    if role == "dev":
        return {int(j): float(rate.drop(j).mean()) for j in items}
    return {int(j): float(rate.mean()) for j in items}


def prior_table(ctx, role: str, items: list[int], frame_pids: list[str], kind: str, seed: int) -> dict[tuple[str, int], float]:
    """{(pid, item): P(YES)} for every frame pid and item of the stage, with the stage's training rule."""
    dev_items = [int(j) for j in ctx.lock["products"]["dev_products"]]
    price = getattr(ctx, "regular_price", {}) or {}
    if role == "dev":
        if not set(items) <= set(dev_items):
            raise ValueError("dev-stage ML prior asked to predict a non-dev product")
        yl = training_rows(ctx, "dev")
        folds = {p: fold_of(p, seed) for p in set(yl["pid"]) | set(frame_pids)}
        out = {}
        for j in items:                     # leave the target product out ...
            other = yl[yl["item"] != j]
            for f in range(N_FOLDS):        # ... and the predicted person out
                pred = [p for p in frame_pids if folds[p] == f]
                if pred:
                    tr = other[other["pid"].map(folds) != f]
                    out.update(predictions(tr, ctx.profiles, ctx.options, pred, [j], price, kind, seed))
        return out
    if role == "test":
        yl = training_rows(ctx, "test")
        if set(frame_pids) & set(yl["pid"]):
            raise ValueError("test-stage ML prior: a predicted person is in the training set")
        if set(items) & set(dev_items):
            raise ValueError("test-stage ML prior asked to predict a dev product")
        return predictions(yl, ctx.profiles, ctx.options, frame_pids, list(items), price, kind, seed)
    raise ValueError(role)
