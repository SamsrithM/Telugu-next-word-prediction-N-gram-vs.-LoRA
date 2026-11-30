# Task Spec (frozen)

## 1. Task
Telugu next-word prediction. Given the previous words of a sentence,
return a ranked list of the top 5 candidates for the next word.
Correct = candidate exactly equals the true next word.

## 2. Definitions
- **Word:** whitespace-separated string, Unicode NFC-normalized,
  leading/trailing punctuation stripped. No character-level splitting.
- **Context:** previous words within the same sentence only (never crosses
  sentence boundaries). `<s>` marks sentence start. Max 10 words.
- **OOV target:** a true next word that is not in the n-gram vocabulary
  (top 200k words from the training split).

## 3. Data
- Split by document (not sentence): 90/5/5 train/val/test, seed=42.
- Main test set: >=3 context words, up to 5 positions per sentence,
  ~20k examples, saved once to `test_examples.jsonl`, never regenerated.
- Ablation test sets: context length = 1, 3, 5, 10.

## 4. Metrics
- **Top-1 accuracy:** fraction of examples where candidate #1 is correct.
- **Top-5 accuracy:** fraction where the true word is among the 5 candidates.
- **MRR@5:** mean of 1/rank of the true word (0 if not in top 5).
- **Bits per character (BPC):** sentence log2-probability divided by the
  number of characters; used to compare n-gram and subword LLM fairly.
- **Confidence intervals:** bootstrap 95% CI (1000 resamples) on all metrics.
- **Slices:** every metric reported separately for in-vocab and OOV targets.

## 5. Systems compared
1. Kneser-Ney n-gram, orders 2 to 5 (best order chosen on validation)
2. Base LLM, zero-shot (no fine-tuning)
3. LoRA-tuned LLM (main system)
4. Hybrid: n-gram candidates reranked by LLM (optional)

## 6. Hypotheses
- **H1:** The LoRA LLM achieves higher Top-5 accuracy than the best n-gram.
- **H2:** The LoRA advantage is larger on rare words and OOV targets,
  because the LLM generalizes over Telugu morphology.
- **H3:** The n-gram is competitive on frequent fixed phrases and is
  orders of magnitude smaller and faster at inference.
- **H4:** Tokenizer fertility (tokens per word) strongly affects LLM quality
  on Telugu; lower fertility gives better results.
- Falsified hypotheses will be reported as findings, not hidden.

## 7. Scope
- Compute: free Kaggle/Colab GPU. Models 0.3B to 2B with LoRA/QLoRA.
- Timeline: about 2 weeks.
- Non-goals: chat/instruction tuning, sentence generation.