"""Build the balanced training file and the natural-mix test file from the raw Yelp reviews.

    python data_prep/build_datasets.py yelp_academic_dataset_review.json --out-dir data

Training file: the first 40,000 non-empty reviews of each star rating, in file order.
Test file: the last 20,000 lines. The script stops if the two overlap, and reports how many
test reviews share a user or a business with the training file.
"""
import argparse
import json
import sys
from collections import Counter, deque
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from yelp_sentiment.data import TEST_FILE, TRAIN_FILE  # noqa: E402


def build(source, out_dir, per_star, test_size):
    out_dir.mkdir(parents=True, exist_ok=True)
    counts, users, businesses = Counter(), set(), set()
    last_train_line, n_lines, tail = 0, 0, deque(maxlen=test_size)
    with open(source, encoding="utf-8") as raw, open(out_dir / TRAIN_FILE, "w", encoding="utf-8") as train:
        for n_lines, line in enumerate(raw, 1):
            tail.append(line)
            if sum(counts.values()) == 5 * per_star:
                continue
            review = json.loads(line)
            star = int(review["stars"])
            if counts[star] < per_star and (review.get("text") or "").strip():
                train.write(line)
                counts[star] += 1
                users.add(review["user_id"])
                businesses.add(review["business_id"])
                last_train_line = n_lines
    if sum(counts.values()) < 5 * per_star:
        raise SystemExit(f"Not enough reviews for {per_star:,} per star: {dict(counts)}")
    if last_train_line > n_lines - len(tail):
        raise SystemExit("Training and test files overlap; use a smaller --per-star or --test-size.")
    (out_dir / TEST_FILE).write_text("".join(tail), encoding="utf-8")

    test = [json.loads(line) for line in tail]
    print(f"Training: {sum(counts.values()):,} reviews from the first {last_train_line:,} of {n_lines:,} lines")
    print(f"Test: {len(test):,} reviews, stars {dict(sorted(Counter(int(r['stars']) for r in test).items()))}")
    print(f"Test reviews whose user is in training: {sum(r['user_id'] in users for r in test):,}")
    print(f"Test reviews whose business is in training: {sum(r['business_id'] in businesses for r in test):,}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", type=Path)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--per-star", type=int, default=40_000)
    parser.add_argument("--test-size", type=int, default=20_000)
    args = parser.parse_args()
    build(args.source, args.out_dir, args.per_star, args.test_size)
