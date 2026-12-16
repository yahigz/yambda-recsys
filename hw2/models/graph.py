"""LightGCN с двумя шагами распространения. Обучение BPR с оптимизатором Adam."""
import numpy as np
from scipy import sparse
from scipy.special import expit
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits


def interactions(part, users, n_items, label):
    rows, cols = [], []
    for u, uid in enumerate(users):
        items = [j for j, y in part[uid].items() if y == label]
        rows.extend([u] * len(items))
        cols.extend(items)
    return sparse.csr_matrix((np.ones(len(rows), np.float32), (rows, cols)),
                             shape=(len(users), n_items))


def propagate(x, adj):
    # Матрица смежности симметрична, поэтому при обратном проходе используем тот же оператор.
    x1 = adj @ x
    return (x + x1 + adj @ x1) / 3


def lightgcn(pos, neg, seed, dim=32, epochs=35, lr=.025, reg=1e-4):
    rng = np.random.default_rng(seed)
    n_users, n_items = pos.shape
    adjacency = sparse.bmat([[None, pos], [pos.T, None]], format="csr")
    degree = adjacency.sum(axis=1).A1
    d = sparse.diags(1 / np.sqrt(np.maximum(degree, 1)))
    adj = (d @ adjacency @ d).tocsr()
    initial = rng.normal(0, .08, (n_users + n_items, dim)).astype("f")
    first = np.zeros_like(initial)
    second = np.zeros_like(initial)
    u, i = pos.nonzero()
    nneg = np.diff(neg.indptr)
    valid = nneg[u] > 0
    u, i = u[valid], i[valid]
    if not len(u):
        raise ValueError("No BPR triplets")
    losses = []
    for step in range(1, epochs + 1):
        # Для каждой единицы выбираем случайный явный ноль того же пользователя.
        j = neg.indices[neg.indptr[u] + rng.integers(nneg[u])]
        mixed = propagate(initial, adj)
        readers, articles = mixed[:n_users], mixed[n_users:]
        margin = np.einsum("ij,ij->i", readers[u], articles[i] - articles[j])
        losses.append(float(np.logaddexp(0, -margin).mean()))
        weight = expit(-margin)
        deriv = sparse.csr_matrix((np.r_[-weight, weight], (np.r_[u, u], np.r_[i, j])),
                                  shape=pos.shape)
        grad = np.vstack([deriv @ articles, deriv.T @ readers])
        grad = propagate(grad, adj) + reg * initial
        first = .9 * first + .1 * grad
        second = .999 * second + .001 * grad**2
        initial -= lr * (first / (1 - .9**step)) / (np.sqrt(second / (1 - .999**step)) + 1e-8)
    vectors = propagate(initial, adj)[n_users:]
    vectors[degree[n_users:] == 0] = 0
    return normalize(vectors), losses


def graph_neighbors(vectors, anchors, k, batch=256):
    # Считаем сходство блоками по batch опор, чтобы ограничить расход памяти.
    active = np.flatnonzero(np.any(vectors, axis=1))
    matrix = vectors[active]
    result = []
    with threadpool_limits(limits=4, user_api="blas"):
        for start in range(0, len(anchors), batch):
            ids = anchors[start:start + batch]
            sim = vectors[ids] @ matrix.T
            sim[np.arange(len(ids)), np.searchsorted(active, ids)] = -np.inf
            top = np.argpartition(-sim, k-1, axis=1)[:, :k]
            values = np.take_along_axis(sim, top, axis=1)
            order = np.lexsort((top, -values), axis=1)
            result.append(active[np.take_along_axis(top, order, axis=1)])
    return np.vstack(result).astype("i")
