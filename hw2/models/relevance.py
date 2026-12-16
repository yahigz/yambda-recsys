"""Разметка пар и обучение фильтра релевантности."""
import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits
from .retrieval import tfidf, cosine


def teacher(docs, a, j, seed):
    full = tfidf((f'{title} {body}' for title, body in docs), 60000, min_df=5)
    with threadpool_limits(limits=4, user_api='blas'):
        lsa = TruncatedSVD(64, n_iter=5, random_state=seed)
        topics = normalize(lsa.fit_transform(full))
    lexical = cosine(full, a, j, batch=4000)
    semantic = cosine(topics, a, j)
    return lexical, semantic


def pair_features(docs, x, anchors, neighbors, graph, pos, neg):
    """Признаки из H и текстов. Порядок строк соответствует развёрнутым спискам i2i."""
    import pandas as pd
    a = np.repeat(anchors, neighbors.shape[1])
    # Пустые позиции в текстовых списках исключаются перед обучением и оценкой.
    j = np.maximum(neighbors.ravel(), 0)
    assert (a != neighbors.ravel()).all()
    titles = tfidf((t for t, _ in docs), 50000, min_df=2)
    likes = pos.sum(axis=0).A1
    total = likes + neg.sum(axis=0).A1
    rate = (likes + 10 * likes.sum() / total.sum()) / (total + 10)
    features = pd.DataFrame({
        'lead': cosine(x, a, j), 'title': cosine(titles, a, j),
        'a_count': total[a], 'j_count': total[j],
        'a_rate': rate[a], 'j_rate': rate[j], 'j_likes': likes[j],
    })
    if graph is not None:
        features.insert(2, 'graph', cosine(graph, a, j))
    return features


def fit_filter(features, anchors, neighbors, ids, lexical, semantic, seed, columns=("lead", "title", "graph")):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    # Обе ориентации пары попадают в одну часть разбиения.
    a = anchors[ids // neighbors.shape[1]].astype('int64')
    j = neighbors.ravel()[ids].astype('int64')
    bucket = (np.minimum(a,j)*1000003 + np.maximum(a,j)*1000033 + seed) % 10
    labels = (lexical >= .06) & (semantic >= .5)
    columns = list(columns)
    sample = features[columns].iloc[ids]
    model = make_pipeline(StandardScaler(), LogisticRegression(random_state=seed))
    model.fit(sample[bucket < 7], labels[bucket < 7])
    rel = model.predict_proba(features[columns])[:, 1].astype('f')
    return rel, labels, bucket, model
