"""Потоковое чтение данных из архива Дзена."""
import csv
import gzip
import hashlib
import io
import json
import tarfile
from collections import Counter
from pathlib import Path


def rows(archive, filename):
    csv.field_size_limit(128 * 1024**2)
    with tarfile.open(archive, "r|gz") as tar:
        for member in tar:
            if member.isfile() and Path(member.name).name == filename:
                with gzip.GzipFile(fileobj=tar.extractfile(member)) as packed:
                    with io.TextIOWrapper(packed, encoding="utf-8-sig", newline="") as stream:
                        yield from csv.DictReader(stream)
                return
    raise FileNotFoundError(filename)


def parse(field):
    # В словарях ключи записаны в одинарных кавычках. Сохраняем ID строками.
    ratings = json.loads(field.replace("'", "\""))
    if not isinstance(ratings, dict) or not set(ratings.values()) <= {0, 1}:
        raise ValueError("Expected a mapping from item ID to 0 or 1")
    return ratings


def split(uid, train, seed):
    def key(item):
        return hashlib.sha256(f"{seed}|{uid}|{item}".encode()).digest(), item
    ids = sorted(train, key=key)
    n = len(ids)
    m = max(1, n // 5) if n >= 3 else 0
    return tuple({i: train[i] for i in part}
                 for part in (ids[:n-2*m], ids[n-2*m:n-m], ids[n-m:]))


def profile(archive):
    """Сводные данные по train, длины историй и число оценок статей."""
    users, frequency, counts = {}, Counter(), Counter()
    for row in rows(archive, "user_ratings.gz"):
        uid = row["userId"]
        if uid in users:
            raise ValueError(f"Duplicate user {uid}")
        train = parse(row["trainRatings"])
        counts.update(train.values())
        frequency.update(train.keys())
        users[uid] = len(train)
    return users, frequency, counts


def sample_users(lengths, n, seed):
    key = lambda uid: (hashlib.sha256(f"{seed}|{uid}".encode()).digest(), uid)
    return sorted(lengths, key=key)[:n]


def load_train(archive, users, seed, index):
    selected = set(users)
    parts = {}, {}, {}
    for row in rows(archive, "user_ratings.gz"):
        uid = row["userId"]
        if uid not in selected:
            continue
        train = parse(row["trainRatings"])
        h, s, v = split(uid, train, seed)
        assert len(h) + len(s) + len(v) == len(train) and h | s | v == train
        for out, chunk in zip(parts, (h, s, v)):
            out[uid] = {index[i]: y for i, y in chunk.items()}
    assert set(parts[0]) == selected
    return parts


def load_test(archive, users, index):
    selected = set(users)
    return {row["userId"]: {index.get(i, i): y for i, y in parse(row["testRatings"]).items()}
            for row in rows(archive, "user_ratings.gz") if row["userId"] in selected}


def documents(archive):
    meta = {}
    for row in rows(archive, "item_meta.gz"):
        key = row["itemId"]
        if key in meta:
            raise ValueError(f"Duplicate item {key}")
        meta[key] = (row["title"].strip(), row["content"].strip())
    keys = sorted(meta)
    return {key: i for i, key in enumerate(keys)}, [meta[key] for key in keys]
