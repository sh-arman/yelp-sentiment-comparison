import json

import numpy as np
import pytest

from yelp_sentiment.data import TEST_FILE, TRAIN_FILE

WORDS = {1: "awful rude never", 2: "slow cold bland", 3: "okay average fine", 4: "good tasty nice", 5: "great love best"}


def write_reviews(path, stars, rng):
    filler = [f"word{i}" for i in range(300)]
    with open(path, "w") as out:
        for i, star in enumerate(stars):
            length = int(rng.integers(5, 40)) if i % 20 else 450
            shown = int(np.clip(star + rng.choice([-1, 0, 0, 0, 1]), 1, 5))
            tokens = list(rng.choice(filler, length)) + list(rng.choice(WORDS[shown].split(), 2))
            rng.shuffle(tokens)
            out.write(json.dumps({"review_id": f"{path.name}{i}", "user_id": f"u{i % 50}", "business_id": f"b{i % 30}",
                                  "stars": float(star), "text": " ".join(tokens)}) + "\n")


@pytest.fixture(scope="session")
def data_dir(tmp_path_factory):
    """Synthetic reviews: no Yelp text is needed to test the pipeline."""
    folder = tmp_path_factory.mktemp("data")
    rng = np.random.default_rng(0)
    write_reviews(folder / TRAIN_FILE, rng.permutation(np.repeat([1, 2, 3, 4, 5], 100)), rng)
    write_reviews(folder / TEST_FILE, rng.choice([1, 2, 3, 4, 5], 300, p=[0.2, 0.07, 0.08, 0.17, 0.48]), rng)
    return folder


@pytest.fixture(scope="session")
def tiny_transformer(tmp_path_factory):
    """A two-layer DistilBERT with random weights, so tests need no download."""
    from transformers import DistilBertConfig, DistilBertModel, DistilBertTokenizerFast

    folder = tmp_path_factory.mktemp("tiny")
    letters = "abcdefghijklmnopqrstuvwxyz0123456789"
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", *letters, *(f"##{c}" for c in letters),
             *(w for group in WORDS.values() for w in group.split())]
    (folder / "vocab.txt").write_text("\n".join(vocab))
    DistilBertTokenizerFast(vocab=str(folder / "vocab.txt")).save_pretrained(folder)
    config = DistilBertConfig(vocab_size=len(vocab), dim=32, hidden_dim=64, n_layers=2, n_heads=2)
    DistilBertModel(config).save_pretrained(folder)
    return str(folder)
