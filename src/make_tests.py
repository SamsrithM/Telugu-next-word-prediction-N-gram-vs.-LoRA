
import json
import random
from pathlib import Path

from utils import load_config


def load_sents(path):
    sentences = []

    with open(path, encoding="utf-8") as f:
        for line in f:
            doc = json.loads(line)
            sentences.extend(
                s.split() for s in doc["sents"]
            )

    return sentences


def build(sents, ctx_len, cfg, rng, exact=False):

    examples = []

    for words in sents:

        lo = (
            ctx_len
            if exact
            else cfg["context"]["min_main"]
        )

        positions = list(range(lo, len(words)))

        rng.shuffle(positions)

        for i in positions[
            :cfg["test"]["positions_per_sentence"]
        ]:

            max_context = (
                ctx_len
                if exact
                else cfg["context"]["max"]
            )

            start = max(0, i - max_context)

            examples.append({
                "context": words[start:i],
                "target": words[i],
                "full_sentence": " ".join(words)
            })

    rng.shuffle(examples)

    return examples[:cfg["test"]["target_size"]]


def main(split_dir="data/splits"):

    cfg = load_config()

    sents = load_sents(
        f"{split_dir}/test.jsonl"
    )

    sets = {
        "test_examples": build(
            sents,
            None,
            cfg,
            random.Random(cfg["seed"])
        )
    }

    for c in cfg["context"]["ablation"]:

        sets[f"test_ctx{c}"] = build(
            sents,
            c,
            cfg,
            random.Random(cfg["seed"] + c),
            exact=True
        )

    for name, examples in sets.items():

        path = Path(split_dir) / f"{name}.jsonl"

        with open(path, "w", encoding="utf-8") as f:

            for example in examples:
                f.write(
                    json.dumps(
                        example,
                        ensure_ascii=False
                    ) + "\n"
                )

        print(name, len(examples))


if __name__ == "__main__":
    main()
