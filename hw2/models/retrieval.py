"""Поиск соседей по текстам и объединение списков."""
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sparse_dot_topn import sp_matmul_topn


def tfidf(texts, max_features, min_df=3):
    return TfidfVectorizer(min_df=min_df, max_df=.35, max_features=max_features,
                           sublinear_tf=True, dtype=np.float32).fit_transform(texts).tocsr()


def text_neighbors(docs, anchors, k):
    x = tfidf((f"{title} {title} {body[:350]}" for title, body in docs), 80000)
    sims = sp_matmul_topn(x[anchors], x.T.tocsr(), top_n=k+1, threshold=0.,
                          sort=True, n_threads=4)
    items = np.full((len(anchors), k), -1, dtype="i")
    for row, anchor in enumerate(anchors):
        sl = slice(sims.indptr[row], sims.indptr[row + 1])
        js, scores = sims.indices[sl], sims.data[sl]
        order = np.lexsort((js, -scores))
        js = js[order]
        js = js[js != anchor][:k]
        items[row, :len(js)] = js
    return x, items


def fuse(text, graph, k):
    """Объединение списков по обратным рангам (RRF). Значение -1 означает пропуск."""
    result = np.full((len(text), k), -1, "i")
    for row, (left, right) in enumerate(zip(text, graph)):
        scores = {}
        for source in (left, right):
            for rank, item in enumerate(source, 1):
                if item >= 0:
                    scores[item] = scores.get(item, 0) + 1 / (60 + rank)
        best = sorted(scores, key=lambda j: (-scores[j], j))[:k]
        result[row, :len(best)] = best
    return result


def cosine(x, a, j, batch=20000):
    result = np.empty(len(a), dtype="f")
    for start in range(0, len(a), batch):
        sl = slice(start, start+batch)
        left, right = x[a[sl]], x[j[sl]]
        if isinstance(x, np.ndarray):
            result[sl] = np.einsum("ij,ij->i", left, right)
        else:
            result[sl] = left.multiply(right).sum(axis=1).A1
    return result
