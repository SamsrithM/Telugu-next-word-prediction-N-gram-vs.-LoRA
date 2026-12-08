
import re
import json
import random
import unicodedata
from pathlib import Path
from tqdm import tqdm

from utils import load_config, set_seed, normalize_word

TELUGU_RE = re.compile(r"[\u0C00-\u0C7F]")
URL_RE = re.compile(r"https?://\S+|www\.\S+")
TAG_RE = re.compile(r"<[^>]+>")
SENT_RE = re.compile(r"(?<=[.?!।])\s+")

MIN_WORDS = 4
MAX_WORDS = 80
MIN_TELUGU_RATIO = 0.8


def telugu_ratio(s):
    chars = [
        c for c in s
        if not c.isspace() and not c.isdigit()
    ]

    if not chars:
        return 0.0

    return sum(
        1 for c in chars
        if TELUGU_RE.match(c)
    ) / len(chars)


def clean_text(text):
    text = unicodedata.normalize("NFC", text)
    text = URL_RE.sub(" ", text)
    text = TAG_RE.sub(" ", text)
    return text


def doc_to_sentences(text):
    sents = []

    for line in clean_text(text).split("\n"):
        line = line.strip()

        if not line:
            continue

        for s in SENT_RE.split(line):

            words = [
                normalize_word(w)
                for w in s.split()
            ]

            words = [w for w in words if w]

            if not (MIN_WORDS <= len(words) <= MAX_WORDS):
                continue

            joined = " ".join(words)

            if telugu_ratio(joined) < MIN_TELUGU_RATIO:
                continue

            sents.append(joined)

    return sents


def split_docs(n_docs, cfg):
    idx = list(range(n_docs))

    random.Random(cfg["seed"]).shuffle(idx)

    n_val = int(n_docs * cfg["split"]["val"])
    n_test = int(n_docs * cfg["split"]["test"])

    return {
        "test": set(idx[:n_test]),
        "val": set(idx[n_test:n_test+n_val]),
        "train": set(idx[n_test+n_val:])
    }


def main(ds, out_dir="data/splits"):

    cfg = load_config()
    set_seed(cfg["seed"])

    Path(out_dir).mkdir(
        parents=True,
        exist_ok=True
    )

    assignment = split_docs(len(ds), cfg)

    seen = set()
    stats = {}

    for name in ["test", "val", "train"]:

        n_sent = 0
        n_doc = 0

        output_path = Path(out_dir) / f"{name}.jsonl"

        with open(output_path, "w", encoding="utf-8") as f:

            for i in tqdm(
                sorted(assignment[name]),
                desc=f"Processing {name}"
            ):

                sentences = doc_to_sentences(ds[i]["text"])

                unique = []
                local_seen = set()

                for s in sentences:
                    if s not in seen and s not in local_seen:
                        unique.append(s)
                        local_seen.add(s)

                seen.update(local_seen)

                if unique:
                    f.write(json.dumps(
                        {
                            "doc_id": i,
                            "sents": unique
                        },
                        ensure_ascii=False
                    ) + "\n")

                    n_doc += 1
                    n_sent += len(unique)

        stats[name] = {
            "docs": n_doc,
            "sentences": n_sent
        }

    print(json.dumps(stats, indent=2))

    return stats
