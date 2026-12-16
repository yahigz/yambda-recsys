"""Обучение CatBoost и сборка персональной выдачи."""
import numpy as np
from catboost import CatBoostClassifier


def observed(histories, heldout, anchors, neighbors, size):
    lookup = np.full(size, -1, 'i')
    lookup[anchors] = np.arange(len(anchors))
    target = np.full(size, -1, np.int8)
    width = neighbors.shape[1]
    ids, labels, groups = [], [], []
    offset = 0
    for uid, hist in histories.items():
        liked = [i for i, y in hist.items() if y == 1]
        rows = lookup[liked]
        valid = np.flatnonzero(rows >= 0)
        row = rows[valid]
        answers = heldout[uid]
        keys = list(answers)
        target[keys] = list(answers.values())
        candidates = neighbors[row]
        values = np.where(candidates >= 0, target[candidates], -1)
        r, c = np.where(values >= 0)
        ids.append(row[r]*width + c)
        labels.append(values[r, c])
        groups.append(offset + valid[r])
        offset += len(liked)
        target[keys] = -1
    return tuple(map(np.concatenate, (ids, labels, groups))) + (offset,)


def train_ranker(features, observed_s, keep, seed):
    ids, y, _, _ = observed_s
    selected = keep[ids]
    model = CatBoostClassifier(iterations=140, depth=6, learning_rate=.07, l2_leaf_reg=4,
                               loss_function='Logloss', random_seed=seed, thread_count=4,
                               verbose=False, allow_writing_files=False)
    model.fit(features.iloc[ids[selected]], y[selected])
    scores = np.zeros(len(features), dtype='f')
    scores[keep] = model.predict_proba(features.loc[keep], thread_count=4)[:, 1]
    return scores, model


def recommend(histories, anchors, neighbors, keep, size, M, scores=None, popularity=None, blends=None, likes=None):
    """Убираем повторы по лучшей позиции. Все сортировки получают одни и те же M кандидатов."""
    scores = {} if scores is None else scores
    blends = {} if blends is None else blends
    lookup = np.full(size, -1, 'i')
    lookup[anchors] = np.arange(len(anchors))
    width = neighbors.shape[1]
    result = {name: {} for name in ['Пул', *scores, *blends]}
    if popularity is not None:
        result['Популярность'] = {}
    excluded = np.zeros(size, bool)
    for uid, hist in histories.items():
        seen = list(hist)
        excluded[seen] = True
        rows = lookup[[i for i, y in hist.items() if y == 1]]
        rows = rows[rows >= 0]
        ids = (rows[:,None]*width + np.arange(width)).ravel()
        items = neighbors.ravel()[ids]
        ok = (items >= 0) & keep[ids] & ~excluded[items]
        ids, items = ids[ok], items[ok]
        unique, inv = np.unique(items, return_inverse=True)
        best = np.full(len(unique), width, 'i')
        np.minimum.at(best, inv, ids % width)
        top = np.lexsort((unique, best))[:M]
        pool = unique[top]
        result['Пул'][uid] = pool
        # Для каждого кандидата считаем число опор, которые его рекомендуют.
        support = np.bincount(inv, minlength=len(unique))[top]
        ranks = {}
        for name, values in scores.items():
            maximum = np.full(len(unique), -np.inf, 'f')
            np.maximum.at(maximum, inv, values[ids])
            ranks[name] = maximum[top]
        for name, (source, alpha, beta) in blends.items():
            ranks[name] = ranks[source] * support**alpha * (1 + likes[pool])**beta
        for name, values in ranks.items():
            order = np.lexsort((pool, -values))[:10]
            chosen = pool[order]
            if len(chosen) < 10 and popularity is not None:
                extra = [j for j in popularity[:len(hist)+20] if j not in hist and j not in chosen]
                chosen = np.r_[chosen, np.asarray(extra[:10-len(chosen)], dtype='i')]
            result[name][uid] = chosen
        if popularity is not None:
            result['Популярность'][uid] = popularity[~excluded[popularity]][:10]
        excluded[seen] = False
    return result
