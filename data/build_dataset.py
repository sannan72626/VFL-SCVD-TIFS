"""
Build smartbugs_dataset.json from:
  - SmartBugs Curated (ground-truth labels from directory names)
  - SmartBugs Wild (Slither-derived labels from wild_labels.json)

Output: data/smartbugs_dataset.json
  vocab_size: 3007 (tokens 0-6 reserved: 0=PAD, 1=UNK, 2-6=spare)
  max_seq_len: 128
  samples: list of {input_ids, label}
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).parent.parent
CURATED_DIR = ROOT / "data" / "smartbugs_curated" / "dataset"
WILD_LABELS_FILE = ROOT / "data" / "wild_labels.json"
OUT_FILE = ROOT / "data" / "smartbugs_dataset.json"

CURATED_LABEL_MAP = {
    "reentrancy": 1,
    "arithmetic": 2,
    "time_manipulation": 3,
}
# All other curated categories map to 0 (clean / other vulnerability)

VOCAB_SIZE = 3007
MAX_SEQ_LEN = 256
RESERVED = 7     # token ids 0-6 are reserved (PAD=0, UNK=1, 2-6 spare)
PAD_ID = 0
UNK_ID = 1
MIN_PER_CLASS = 100  # minimum samples required per class; imbalance handled via weighted loss
NUM_CLASSES = 4


def strip_comments(text: str) -> str:
    text = re.sub(r"//[^\n]*", " ", text)
    text = re.sub(r"/\*.*?\*/", " ", text, flags=re.DOTALL)
    return text


def tokenize(text: str) -> list[str]:
    text = strip_comments(text).lower()
    tokens = re.split(r"[\s\[\]{};(),=!<>&|+\-*/%^~?:.\"'\\]+", text)
    return [t for t in tokens if t and len(t) <= 64]


def build_vocab(all_texts: list[str]) -> dict[str, int]:
    freq: Counter = Counter()
    for text in all_texts:
        freq.update(tokenize(text))
    capacity = VOCAB_SIZE - RESERVED
    top = [tok for tok, _ in freq.most_common(capacity)]
    return {tok: i + RESERVED for i, tok in enumerate(top)}


def encode(text: str, vocab: dict[str, int]) -> list[int]:
    tokens = tokenize(text)
    ids = [vocab.get(t, UNK_ID) for t in tokens]
    ids = ids[:MAX_SEQ_LEN]
    ids += [PAD_ID] * (MAX_SEQ_LEN - len(ids))
    return ids


def load_curated() -> list[tuple[str, int]]:
    samples = []
    for cat_dir in sorted(CURATED_DIR.iterdir()):
        if not cat_dir.is_dir():
            continue
        label = CURATED_LABEL_MAP.get(cat_dir.name, 0)
        for sol_file in sorted(cat_dir.glob("*.sol")):
            try:
                text = sol_file.read_text(errors="ignore")
                if len(text.strip()) < 20:
                    continue
                samples.append((text, label))
            except OSError:
                pass
    return samples


def load_wild() -> list[tuple[str, int]]:
    if not WILD_LABELS_FILE.exists():
        print(f"WARNING: {WILD_LABELS_FILE} not found — skipping wild contracts.")
        return []
    with open(WILD_LABELS_FILE) as f:
        wild_labels: dict[str, int] = json.load(f)
    samples = []
    for path_str, label in wild_labels.items():
        p = Path(path_str)
        try:
            text = p.read_text(errors="ignore")
            if len(text.strip()) < 20:
                continue
            samples.append((text, label))
        except OSError:
            pass
    return samples


def check_and_collect(samples: list[tuple[str, int]]) -> tuple[list[tuple[str, int]], dict[int, int]]:
    by_class: dict[int, list] = defaultdict(list)
    for item in samples:
        by_class[item[1]].append(item)

    counts = {k: len(v) for k, v in by_class.items()}
    print("Raw class counts:", counts)

    class_names = {0: "clean", 1: "reentrancy", 2: "arithmetic", 3: "time_manipulation"}
    short = []
    for label in range(NUM_CLASSES):
        n = counts.get(label, 0)
        if n < MIN_PER_CLASS:
            short.append((label, class_names.get(label, str(label)), n))
    if short:
        print(f"\nERROR: The following classes have fewer than MIN_PER_CLASS={MIN_PER_CLASS}:")
        for label, name, n in short:
            print(f"  label {label} ({name}): {n} available (need {MIN_PER_CLASS})")
        print("Run data/label_wild.py --resume to collect more wild contracts, "
              "then re-run this script.")
        sys.exit(1)

    # Use ALL samples — imbalance is handled via class-weighted loss during training.
    all_out = []
    for label in sorted(by_class.keys()):
        items = by_class[label]
        all_out.extend(items)
        print(f"  label {label} ({class_names.get(label, '?'):20s}): {len(items)} samples")
    return all_out, counts


def main():
    print("Loading curated contracts ...")
    curated = load_curated()
    print(f"  {len(curated)} curated samples")

    print("Loading wild contracts ...")
    wild = load_wild()
    print(f"  {len(wild)} wild samples")

    all_samples = curated + wild
    if not all_samples:
        print("ERROR: no samples loaded", file=sys.stderr)
        sys.exit(1)

    by_cls = Counter(label for _, label in all_samples)
    print(f"\nAll samples before filtering: {dict(by_cls)}")

    print("\nCollecting all samples (no cap) ...")
    balanced, raw_counts = check_and_collect(all_samples)

    by_cls2 = Counter(label for _, label in balanced)
    print(f"Final dataset: {dict(by_cls2)}")

    print(f"\nBuilding vocab (size={VOCAB_SIZE}) ...")
    all_texts = [text for text, _ in balanced]
    vocab = build_vocab(all_texts)
    print(f"  Distinct surface types in training data: "
          f"{len(Counter(t for text in all_texts for t in tokenize(text)))}")
    print(f"  Vocab capacity used: {len(vocab)}/{VOCAB_SIZE - RESERVED}")

    print("\nEncoding samples ...")
    dataset_samples = []
    raw_lengths = []
    for text, label in balanced:
        raw_len = len(tokenize(text))
        raw_lengths.append(raw_len)
        ids = encode(text, vocab)
        dataset_samples.append({"input_ids": ids, "label": label})

    total = len(dataset_samples)
    class_weights = [
        total / (NUM_CLASSES * by_cls2.get(i, 1)) for i in range(NUM_CLASSES)
    ]

    out = {
        "vocab_size": VOCAB_SIZE,
        "max_seq_len": MAX_SEQ_LEN,
        "num_classes": NUM_CLASSES,
        "vocab": vocab,
        "samples": dataset_samples,
        "label_distribution": {str(i): by_cls2.get(i, 0) for i in range(NUM_CLASSES)},
        "class_weights": class_weights,
    }

    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_FILE, "w") as f:
        json.dump(out, f)

    mean_len = sum(raw_lengths) / len(raw_lengths) if raw_lengths else 0
    max_len = max(raw_lengths) if raw_lengths else 0
    truncated = sum(1 for l in raw_lengths if l > MAX_SEQ_LEN)
    all_surface_tokens = Counter(t for text in all_texts for t in tokenize(text))
    vocab_coverage = len(vocab) / len(all_surface_tokens) * 100 if all_surface_tokens else 0

    print(f"\n=== Dataset Summary ===")
    print(f"Total samples:  {len(dataset_samples)}")
    print(f"vocab_size:     {VOCAB_SIZE}")
    print(f"max_seq_len:    {MAX_SEQ_LEN}")
    print(f"Seq length (before truncation): mean={mean_len:.1f}, max={max_len}")
    print(f"Truncated (>{MAX_SEQ_LEN} tokens): {truncated}/{len(dataset_samples)} "
          f"({truncated/len(dataset_samples)*100:.1f}%)")
    print(f"Vocab coverage: {len(vocab)}/{len(all_surface_tokens)} unique tokens "
          f"= {vocab_coverage:.1f}%")
    print(f"Class distribution + weights:")
    for lbl, name in [(0, "clean"), (1, "reentrancy"), (2, "arithmetic"), (3, "time_manipulation")]:
        print(f"  {lbl} ({name:20s}): {by_cls2.get(lbl, 0):5d} samples  weight={class_weights[lbl]:.4f}")
    print(f"Saved → {OUT_FILE} ({OUT_FILE.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
