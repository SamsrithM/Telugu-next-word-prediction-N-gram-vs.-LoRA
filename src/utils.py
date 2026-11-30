import random
import unicodedata
import re
import yaml
import numpy as np


def load_config(path="config.yaml"):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)

    try:
        import torch
        torch.manual_seed(seed)

        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    except ImportError:
        pass


PUNCT = r"""[\s\.,;:!\?\"'()\[\]{}<>«»“”‘’।|/\\\-–—_*#@%^&+=~`]"""


def normalize_word(w: str) -> str:
    """NFC-normalize and strip edge punctuation."""
    w = unicodedata.normalize("NFC", w)
    return re.sub(rf"^{PUNCT}+|{PUNCT}+$", "", w)
