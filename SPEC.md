# Task Spec (frozen)

- Task: Telugu next-word prediction, top-5 ranked candidates
- Word: whitespace token, NFC-normalized, edge punctuation stripped
- Context: previous words within the sentence, <s> at start, max 10
- Main test set: >=3 context words, up to 5 positions/sentence, ~20k examples, seed=42
- Ablation test sets: context = 1, 3, 5, 10
- Split: by document, 90/5/5 train/val/test
- Metrics: Top-1, Top-5, MRR@5, bits-per-character, bootstrap 95% CI
- Slices: in-vocab vs OOV targets
- Systems: KN n-gram (2-5), base LLM zero-shot, LoRA LLM, hybrid (optional)
- Hypotheses: H1-H4 (see above)