# e6/: scenario classifier and report writers

Two kinds of files. `classify.py` is the E6 experiment: small text classifiers that guess the scenario from what the
user said, tested as a second opinion next to the chat model. It is not part of the product (T6 explains why) and
the product never imports `e6/`. The other files write experiment reports from stored sessions; they are here
because they share the classifier and its scoring helpers.

| File | Experiment | What it does | Needs beyond the archive |
|---|---|---|---|
| `classify.py` | E6, T4, T4b | trains and applies C0 (TF-IDF + logistic regression), C1 (multilingual-e5-base, untrained), C2 (PhoBERT-base-v2, fine-tuned), C3 (multilingual-e5-small, fine-tuned); picks settings on validation | `data/E6/` stories; scikit-learn; torch and transformers for C1-C3 |
| `report.py` | E6 | the E6 report, including the second-opinion rule on E5 sessions | `data/E6/preds/`, E5 sessions |
| `t4_report.py` | T4 | catalogue v2 stories and C0 retrained on 25 scenarios | `data/E6/`, the retold real cases |
| `t4b_report.py` | T4b | coherent stories and C0 v3 | `data/E6/cases_v2.jsonl`, the retold real cases |
| `t6_report.py` | T6 | test set v2 and the `gemini-3.5-flash-lite` baseline, by account label, the classifiers on v2 | the T6 sessions (in `results/T6/`), C0 weights |
| `e12_report.py` | E12 | untrained Qwen3-4B on test set v2 | the E12 and T6 sessions (in `results/`) |
| `e13_report.py` | E13 | the LoRA runs on test set v2 | `experiments/E13/sessions.jsonl` with both runs, the E12 and T6 sessions, the Opus test sessions of T5 (`data/T5/`); the E13 rows are in `results/E13/run_b/` and `results/E13/run_c/` |

The classifier is saved with `pickle`; load only a file trained here. The retold real cases come from published
police and news reports and are used only for scoring; they are not in the archive.
