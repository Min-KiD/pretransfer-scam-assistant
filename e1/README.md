# e1/: screenshot experiments and the chat fine-tune

Despite the name, this folder holds every experiment that needs a GPU or images: reading chat screenshots (E1, E1b,
E4, E14), and the LoRA fine-tune of the chat model (E13). One file is part of the product: `ocr_service.py`, the
PP-OCRv6 service the GPU box runs for the OCR cross-check (`core/ocr_check.py`).

Images, labels, model outputs and adapters live under `data/` and `.cache/`, which are not in the archive. The real
scam screenshots were used only for scoring and are never shipped. Reports up to E4 and the note files are in
Vietnamese.

| File | Experiment | What it does | Needs beyond the archive |
|---|---|---|---|
| `scenarios.py` | E1 | made-up Vietnamese chat content: every number, name and domain is random | nothing |
| `gen_data.py` | E1 | renders 30 chats x 6 variants with exact labels (Playwright) | Playwright |
| `ocr_paddle.py` | E1 | runs PaddleOCR on every image, caches text lines | PaddleOCR (`requirements-ocr.txt`) |
| `extract.py` | E1, E1b | method A: regex on OCR lines for accounts, phones, links, amounts | nothing |
| `vlm.py` | E1 | methods B and C: Gemini reads the image, without or with the OCR text | `data/E1`, API key |
| `score.py`, `report_notes.md` | E1 | scores E1 and writes its report | `data/E1` and the cached reads |
| `gen_hard.py` | E1b | the 100 hard images (shrunk, double JPEG, photo of a screen, long chats) | `data/E1` |
| `gen_nb.py`, `gen_apply.py`, `gen_review.json` | E1b, E4 | images made by an image model; labels checked by eye (`gen_review.json`), then applied | API key; `data/E1b` |
| `open_models.py` | E1b | open OCR and vision models on the GPU server, one per process | GPU, model downloads |
| `score_e1b.py`, `report_notes_e1b.md` | E1b | scores E1b and writes its report | `data/E1`, `data/E1b` |
| `gen_ref_gt.py`, `gen_ref_review.json` | E4 | labels of the `gen_ref` set from intended strings and two read-backs | `data/E1b/gen_ref` |
| `gen_train.py`, `gen_train_templates.py` | E4 | 4,600 synthetic training and validation screenshots with the exact target JSON | Playwright; API key for text |
| `e4_run.py` | E4 | reads screenshots into JSON with any model (J, Ju, O modes) | images; API keys or a vLLM server |
| `lora_train.py` | E4 | LoRA fine-tune of an open vision model | GPU, `data/E4` |
| `score_e4.py` | E4 | the E4 report (`report_A.md`) over every reader and image set | cached reads |
| `gen_gpt.py` | T6 Part D | a 5-image trial of an image model | API key |
| `chat_lora.py` | E13 | LoRA fine-tune of `Qwen/Qwen3-4B-Instruct-2507` on teacher turns; the Run B and Run C command lines are in its docstring | GPU, `data/T5/opus/` |
| `chat_lora_tf.py` | E13 | teacher-forced check on the validation rows: does an adapter ask when the teacher asks | a vLLM server with the adapters, `data/T5/opus/val_all.jsonl` |
| `ocr_service.py` | E14; in the product | warm PP-OCRv6 HTTP service, bound to 127.0.0.1 | GPU box, `requirements-ocr.txt` |

`e14_ocr_check.py` is the E14 runner; it was written against the reader module of 30 Nov and does not import on this
tree. The E15 reader-check runner was not found (see their sections in `EXPERIMENTS.md`). The
GPU-server driver scripts named in some docstrings are not in the archive either; each docstring gives the
`python -m` command it ran.
