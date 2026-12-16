"""Бинарная релевантность и усреднение по пользователям или группам "пользователь — опора"."""
from collections import Counter
from math import log2, fsum
from statistics import mean


def metrics(order, truth, k=10):
    if k < 1:
        raise ValueError("k must be positive")
    if not truth:
        return None
    ids = list(order)[:k]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate recommendation")
    ranks = [r for r, item in enumerate(ids, 2) if item in truth]
    dcg = fsum(1 / log2(r) for r in ranks)
    idcg = fsum(1 / log2(r+2) for r in range(min(k, len(truth))))
    return len(ranks) / len(truth), dcg / idcg


def evaluate(predictions, histories, heldout, catalog, k=10):
    """Учитываем все допустимые цели в знаменателе, даже если список пуст."""
    counts = Counter(users=len(histories), no_targets=0, outside=0, known=0, targets=0)
    scores = {name: [] for name in predictions}
    for uid, history in histories.items():
        positives = {j for j, y in heldout[uid].items() if y == 1}
        counts["outside"] += len(positives - catalog)
        counts["known"] += len((positives & catalog).intersection(history))
        truth = (positives & catalog).difference(history)
        counts["targets"] += len(truth)
        if not truth:
            counts["no_targets"] += 1
            continue
        for name, recs in predictions.items():
            order = recs[uid]
            if any(j in history or j not in catalog for j in order):
                raise ValueError("Ineligible recommendation")
            scores[name].append(metrics(order, truth, k))
    if counts["no_targets"] == len(histories):
        raise ValueError("No users with targets")
    return {name: {f"Recall@{k}": mean(r), f"NDCG@{k}": mean(n)}
            for name, values in scores.items() for r, n in [zip(*values)]}, dict(counts)


def group_report(observed, keep, neighbors, rel, attr):
    import numpy as np
    ids, y, groups, total = observed
    mask = keep[ids]
    ids, y, groups = ids[mask], y[mask], groups[mask]
    n = np.bincount(groups, minlength=total)
    hits = np.bincount(groups, weights=y, minlength=total).astype(int)
    valid = hits > 0
    mixed = valid & (hits < n)
    counts = dict(total=total, empty=int((n==0).sum()), zeros=int(((n>0)&~valid).sum()),
                  positive_only=int((valid & ~mixed).sum()), mixed=int(mixed.sum()))
    rows = {}
    discount = 1 / np.log2(np.arange(2, 12))
    ideal = np.r_[0, discount.cumsum()][np.minimum(hits, 10)]
    for name, scores in [("Релевантность", rel), ("Аттрактивность", attr)]:
        order = np.lexsort((neighbors.ravel()[ids], -scores[ids], groups))
        rank = np.arange(len(order)) - np.repeat(n.cumsum()-n, n)
        take = rank < 10
        dcg = np.bincount(groups[order[take]], weights=y[order[take]]*discount[rank[take]],
                          minlength=total)
        rows[name] = {"Все с единицей": (dcg[valid]/ideal[valid]).mean(),
                      "С нулями и единицами": (dcg[mixed]/ideal[mixed]).mean()}
    return rows, counts


def paired_delta(predictions, histories, heldout, catalog, comparisons, seed, repeats=2000):
    """Парный bootstrap разности NDCG и Recall по пользователям."""
    import numpy as np
    keys = sorted({key for pair in comparisons for key in pair})
    values = []
    for uid, history in histories.items():
        truth = {j for j, y in heldout[uid].items() if y == 1 and j in catalog and j not in history}
        if truth:
            values.append([metrics(predictions[key][uid], truth) for key in keys])
    values = np.asarray(values)
    delta = np.stack([values[:, keys.index(a)] - values[:, keys.index(b)]
                      for a, b in comparisons], axis=1)
    rng = np.random.default_rng(seed)
    n = len(values)
    draws = []
    for start in range(0, repeats, 50):
        ix = rng.integers(n, size=(min(50, repeats-start), n))
        draws.append(delta[ix].mean(axis=1))
    low, high = np.quantile(np.concatenate(draws), [.025, .975], axis=0)
    return np.column_stack((delta.mean(axis=0)[:, 1], low[:, 1], high[:, 1],
                            delta.mean(axis=0)[:, 0], low[:, 0], high[:, 0]))
