"""Loading, splitting and encoding the Yelp reviews. Every model uses these functions."""
import random
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

SEED = 63
TRAIN_FILE = "yelp_training_reviews_balanced-with-text.json"
TEST_FILE = "yelp_test_reviews.json"
MAX_LEN = 400
MAX_VOCAB = 20_000
TOKEN_PATTERN = r"[a-z0-9']+"
STAR_TO_CLASS = np.array([0, 0, 1, 2, 2])  # index = stars - 1
CLASS_NAMES = {
    "5class": ["1 star", "2 stars", "3 stars", "4 stars", "5 stars"],
    "3class": ["Negative", "Neutral", "Positive"],
}


def set_seed(seed=SEED):
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_reviews(path, limit=None):
    """Read text and stars from a JSON Lines file; `limit` keeps only the first rows."""
    chunks = pd.read_json(path, lines=True, chunksize=50_000, nrows=limit)
    frame = pd.concat([c[["text", "stars"]] for c in chunks], ignore_index=True).dropna()
    frame = frame[frame["stars"].isin([1, 2, 3, 4, 5])]
    return frame.astype({"text": str, "stars": int}).reset_index(drop=True)


def to_labels(stars, task):
    stars = np.asarray(stars, dtype=np.int64)
    return stars - 1 if task == "5class" else STAR_TO_CLASS[stars - 1]


def stratified_indices(strata, size, seed):
    """Sample `size` row positions, keeping each stratum's share."""
    rng = np.random.RandomState(seed)
    strata = np.asarray(strata)
    values, counts = np.unique(strata, return_counts=True)
    size = min(int(size), len(strata))
    take = np.minimum(np.maximum(np.rint(size * counts / len(strata)).astype(int), 1), counts)
    while take.sum() > size:
        take[take.argmax()] -= 1
    while take.sum() < size:
        take[(counts - take).argmax()] += 1
    chosen = np.concatenate([rng.choice(np.flatnonzero(strata == v), size=n, replace=False)
                             for v, n in zip(values, take)])
    rng.shuffle(chosen)
    return chosen


@dataclass
class Split:
    text: np.ndarray
    stars: np.ndarray
    labels: np.ndarray


def make_splits(data_dir, task, limit=None, seed=SEED):
    """80/20 train/validation split plus the held-out test file.

    The split is always stratified on stars, for both tasks, so the validation reviews are
    the same whichever model or label set is used.
    """
    data_dir = Path(data_dir)
    frame = load_reviews(data_dir / TRAIN_FILE, limit)
    train, val = train_test_split(frame, test_size=0.2, random_state=seed, stratify=frame["stars"])
    test = load_reviews(data_dir / TEST_FILE, limit)
    return tuple(Split(f["text"].to_numpy(dtype=object), f["stars"].to_numpy(), to_labels(f["stars"], task))
                 for f in (train, val, test))


def tokenize(text):
    return re.findall(TOKEN_PATTERN, text.lower())


def build_vocab(texts, max_size=MAX_VOCAB):
    counts = Counter()
    for text in texts:
        counts.update(tokenize(text))
    vocab = {"<PAD>": 0, "<UNK>": 1}
    for word, _ in counts.most_common(max_size - 2):
        vocab[word] = len(vocab)
    return vocab


def encode_words(texts, vocab, max_len=MAX_LEN):
    """Right-padded word ids and the true length of each review."""
    ids = np.zeros((len(texts), max_len), dtype=np.int64)
    lengths = np.ones(len(texts), dtype=np.int64)
    for i, text in enumerate(texts):
        row = [vocab.get(t, 1) for t in tokenize(text)[:max_len]] or [1]
        ids[i, :len(row)] = row
        lengths[i] = len(row)
    return ids, lengths
