# Experiments

The record of what the team measured, in id order. Each section says what was asked, what was run, the numbers,
what was decided, the command that produced the result, and what the result does not show.

Ids: **E** = an experiment that compares models or methods. **T** = a test-data or training-data task that also
measured something. **M4** = the account graph. **U** = a product feature that was replayed or measured before it
went in. **D** = a deployment rehearsal. **R** = the release build. Sub-ids (E1b, T1b, T4b, U3a, U3b) and part
names (Part A2, Part B2, Part C) are explained in the section they belong to.

Rows behind the numbers that the README quotes are in [`results/`](results/), with the command that prints each
number. Every other report stayed on the team's machines; a section says so when its rows are not in the archive.
Reports up to E6 were written in Vietnamese, later ones in English.

## Index

| Id | Question | State | Code | Command | Rows |
|---|---|---|---|---|---|
| E1 | Can a model read account numbers, phones, links and amounts from a chat screenshot? | Done | `e1/gen_data.py`, `e1/vlm.py`, `e1/ocr_paddle.py`, `e1/score.py` | `python -m e1.score` | not in archive |
| E1b | Open models on a 16 GB GPU; harder and real screenshots | Done | `e1/gen_hard.py`, `e1/gen_nb.py`, `e1/open_models.py`, `e1/score_e1b.py` | `python -m e1.score_e1b` | not in archive |
| E2, E3 | Code-picked questions or free questions? How often is an ordinary transfer flagged? | Done | `sim/run.py`, `sim/perfect.py` | `python -m sim.run` | not in archive |
| E4 | Screenshot to JSON with a small open vision model, with and without LoRA (M1) | Done, M1 not met | `e1/e4_run.py`, `e1/gen_train.py`, `e1/lora_train.py`, `e1/score_e4.py` | `python -m e1.score_e4` | not in archive |
| E5 | Small open chat models against closed ones (M2) | Done, M2 not met | `sim/e5.py`, `sim/run.py` | `python -m sim.e5` | not in archive |
| E6 | CPU scenario classifier as a second opinion (M3) | Done; replaced by T6, not in the product | `e6/classify.py`, `e6/report.py` | `python -m e6.report` | not in archive |
| E7 | Account graph, first design | Replaced by M4 | `e7/eval.py`, `e7/flow_eval.py`, `e7/models.py` | `python -m e7.eval --data-dir data/E7` (after `python -m e7.gen_graph`) | not in archive |
| E8 | A user coached by the scammer | Not run | none | none | none |
| E9 | Time and cost per session | Not run as its own experiment | none | none | none |
| E10 | Larger open chat models, thinking, Claude Haiku, merged or split image flow | Done | `sim/e5.py`, `sim/e10_d.py` | `python -m sim.e10_d` | not in archive |
| E11 | `gemini-3.8-flash` at high thinking | Stopped by the cost rule | `sim/e5.py`, `sim/e11.py` | `python -m sim.e11` | not in archive |
| E12 | Untrained Qwen3-4B as the chat model on test set v2 | Done | `sim/e5.py`, `e6/e12_report.py` | `python -m e6.e12_report` | [`results/E12/`](results/E12/) |
| E13 | LoRA fine-tune of Qwen3-4B as the chat model (Runs A, B, C) | Done; Run C epoch 2 is in the product | `e1/chat_lora.py`, `e1/chat_lora_tf.py`, `e6/e13_report.py`, `teacher/check_train_file.py` | `python -m e6.e13_report` | [`results/E13/run_b/`](results/E13/run_b/), [`results/E13/run_c/`](results/E13/run_c/) |
| E14 | OCR cross-check of numbers read from a screenshot | Done; in the product | `core/ocr_check.py`, `e1/ocr_service.py`, `e1/e14_ocr_check.py` (does not import on this tree) | `python -m e1.e14_ocr_check report` (needs the cached reads) | not in archive |
| E15 | The product's screenshot reader on real screenshots | Done | `core/reader.py`, `e1/score.py` | runner not found | not in archive |
| E16 | Jev as the decision step, opening message only | Done | `sim/e16_jev.py` | `python -m sim.e16_jev` | not in archive |
| E17 | Chat models with the account line the product sends | Done; the numbers to quote for the product | `sim/e5.py`, `sim/run.py`, `sim/e17_jev.py` | `python -m sim.e5 ... --name-match unknown` | [`results/E17/`](results/E17/) |
| T1 | Fill the story table in one call? (T1, T1b) | Rejected | `core/dialog.py` | not in archive | not in archive |
| T2, T3 | Table-fill fix before the E2 rerun; wallet screen reference | Done | `core/dialog.py`, `sim/fill_eval.py` | `python -m sim.fill_eval --dev` | `tests/fill_dev.json` |
| T4 | Catalogue v2, 25 scenarios, classifier retrained | Done | `sim/cases.py`, `e6/t4_report.py` | `python -m e6.t4_report` | not in archive |
| T4b | Coherent stories, classifier v3 | Done | `sim/cases.py`, `sim/e6_data.py`, `e6/t4b_report.py` | `python -m e6.t4b_report` | not in archive |
| T5 | Teacher dialogues for the fine-tune | Done | `teacher/helper.py`, `teacher/run.py`, `teacher/check_prompt.py` | cannot be rerun from this tree | not in archive |
| T6 | Test set v2 and its first baseline | Done | `sim/t6_cases.py`, `sim/t6_victim_check.py`, `e6/t6_report.py` | `python -m e6.t6_report` | cases: `sim/cases_v2/`; rows: [`results/T6/`](results/T6/) |
| M4 | Account graph in the product (one-step rule) | Done; the session rule was replaced on 3 Dec (M5) | `e7/one_step.py`, `e7/service.py`, `e7/onestep_replay.py` | `python -m e7.onestep_replay` | [`results/M4/`](results/M4/) |
| M5 | Trained graph scorer in the product (3 Dec) | Done; in the product | `e7/multigraph.py`, `e7/scorer.py`, `e7/worker.py`, `e7/train_gbdt.py`, `e7/shipped_replay.py` | `python -m e7.train_gbdt`, then `python -m e7.shipped_replay` | [`results/graph_scorer/`](results/graph_scorer/) |
| U1 | Login, skip and restore | Built; tests only | `app/`, `web/` | `pytest` | none |
| U2 | Report at the conclusion, early stop, light yellow | Done; in the product | `app/main.py`, `core/session.py`, `e7/service.py` | graph rows: `python -m e7.onestep_replay`; early-stop replay script not in archive | [`results/U2/`](results/U2/) |
| U3 | Money-flow rule (U3a, rejected); demo world (U3b); graph floor counts | U3a rejected; U3b and the floor in the product | `e7/gen_transfers.py`, `e7/money.py`, `e7/money_replay.py` | `python -m e7.money_replay` | [`results/U3/`](results/U3/) |
| U4 | Try-outs on the live chain | Done | `web/samples/tryouts.json` | not in archive | not in archive |
| D1 | Rented GPU speed test | Done | none | not in archive | not in archive |
| D2 | Deployment rehearsal | Done | `deploy/` | not in archive | not in archive |
| R1 | Release build: fallback timing | Done | `core/session.py`, `core/settings.py` | not in archive | not in archive |
| S1 | Runtime fixes after a pre-submission read | Done; in the product | `core/chat.py`, `app/main.py`, `deploy/gpu/start.sh` | `pytest tests/test_prompt_bytes.py tests/test_runtime_limits.py` | not in archive |
| S2 | Conclusion wording | Done; in the product | `core/dialog.py` | not in archive | not in archive |

## How to read the numbers

- **Right scenario:** the share of sessions whose final guess is the case's true scenario. "Not enough evidence"
  (`chua_du_can_cu`) counts as wrong.
- **Scam called ordinary:** a scam case whose final guess is an ordinary scenario. **Scam not flagged:** scam called
  ordinary plus scam cases that ended "not enough evidence". **Ordinary flagged:** an ordinary case whose final guess
  is a scam scenario. Tables from T6 on give all three.
- **Guesses, not the product's verdict.** The chat runners (`sim/run.py::run_tu_do`, used by `sim.e5` for E12, E13,
  E17 and T6) call the chat model directly and store its guesses in `preds`; they do not call `core/session.py`, so
  none of the product's floors (red, graph, look-alike) applies. A rerun of those commands on this tree therefore
  scores guesses as before; the stored field `conclusion` is the group of the last guess. Where a section states what
  the floors change, it is a recount of stored sessions (E17).
- **Intervals:** `[a, b]` is a Wilson 95% interval for a rate, or a paired bootstrap interval for a difference.
  Paired tests on the same cases are exact McNemar tests. Each configuration was run once unless a section says
  otherwise.
- **Failed sessions:** a session that ended in an error is left out of the denominator. The reports before T6 do not
  count them. From T6 on, every run in this file has 475 of 475 sessions with a conclusion.
- **Test set v2** (`sim/cases_v2/`, from T6 on) has 475 cases: 225 scam, 250 ordinary. 45 of them were rewritten in
  T6 Part A2 and became easy (see T6). Every 475-case figure is given with the figure on the other 430 cases.
- **The simulated user is told the scenario's description** (`mo_ta`), the same text the chat model matches
  against, and answers questions outside the case's table from it (T6 Part B2). Its answers therefore look more like
  the catalogue than a real person's would. Every chat accuracy in this file is an upper bound for real users.
- **Train and test share a generator.** Test cases and training stories are both drawn by `sim.cases.make_case`
  with the same label prior. 231 of the 475 test cases have a story table identical to a training story of the same
  scenario (count over the 2,587 training sessions of E13 Run C; `python -m teacher.check_train_file`, list in
  `results/shared_tables.txt`). Purpose lines and wording were written by other models and checked apart (T5, T6).
  There is no out-of-distribution test.
- **Split by shared table.** The 231 shared cases are 40 scam and 191 ordinary; the other 244 are 185 scam and 59
  ordinary. `python results/score.py FILE` prints every measure on both halves; E17 gives the table. The fine-tuned
  model's lead on scams called ordinary comes entirely from the cases whose table is not shared.
- **Account label:** the generator draws the receiving account's label by group (ordinary: new 90%, reported 10%;
  scam: new 60%, reported 25%, confirmed 15%), and the chat model sees it. A confirmed label points at a scam. Tables
  from T6 on give the split by label.

## E1: reading strings from clean screenshots

- **Data:** 180 images. 30 chats rendered from HTML (Zalo, Messenger, SMS look) x 6 variants (original, dark,
  cropped, JPEG 40, half size, blurred). 756 strings, all made up. Links contain look-alike characters on purpose.
- **Tested:** PP-OCRv6 + regex; three Gemini models reading the image directly; the same models with the OCR text
  added to the prompt.

| Setup | Accounts | Phones | Links | Amounts | s/image | USD/1000 images |
|---|---|---|---|---|---|---|
| PP-OCRv6 (CPU) + regex | 100% | 100% | 68.7% | 100% | 20.0 | 0 |
| `gemini-3.5-flash-lite` | 95.6% | 100% | 68.2% | 100% | 5.8 | 1.53 |
| `gemini-3.5-flash-lite` + OCR text | 100% | 100% | 65.9% | 100% | 5.5 | 1.62 |
| `gemini-4-carbon` | 100% | 100% | 92.7% | 100% | 18.7 | 16.93 |

- **Links:** 50 of 55 errors or more are `I` vs `l`, which look the same in chat fonts. The domain was read
  correctly in 179/179 links by every setup; all errors are in the random path after `/`.
- **OCR as a cross-check:** it fixed all 8 dropped digits in account numbers for the cheapest model. It does not fix
  links, because OCR makes the same mistake.
- **Who said what:** 100% (1116/1116 messages) for every model.
- **Decision:** the product uses only the domain of a link. OCR stays as a cross-check for account numbers.

Run / report: `python -m e1.gen_data --out data/E1`, `python -m e1.vlm --set E1 ...`, `python -m e1.score --data
data/E1 --out experiments/E1`. Images and per-image rows are not in the archive.

What this does not show: this set is too easy to separate the approaches, and it says nothing about real screenshots.

## E1b: open models, harder images, real screenshots

- **Data:** the E1 set; 100 harder images (shrunk to 33%, saved twice as JPEG, photo of a screen, long chats); 40
  images made by an image model; 20 real scam screenshots published by police and news sites (the real set later grew
  to 56).
- **Tested on a 16 GB GPU:** GLM-OCR, MinerU 2.5 Pro, PaddleOCR-VL 1.6, PP-OCRv6, each followed by regex; GLM-OCR
  also asked for JSON directly.

Strings found, all types together:

| Setup | E1 | Hard | Generated | Real (20) |
|---|---|---|---|---|
| `gemini-3.5-flash-lite` (closed) | 91.4% | 89.7% | 93.0% | 83.7% (36/43) |
| GLM-OCR + regex | 96.4% | 94.6% | 84.3% | 60.5% |
| PP-OCRv6 GPU + regex | 92.9% | 91.8% | 83.7% | 58.1% |
| MinerU 2.5 Pro + regex | 90.5% (67 images) | 92.5% (43 images) | 89.0% | 55.8% |
| PaddleOCR-VL 1.6 + regex | 88.5% (121 images) | 88.3% (70 images) | 86.0% | 51.2% |
| GLM-OCR, image to JSON | 0% | 0% | 0% | 2.3% |

- **Reading text is solved by open models.** PP-OCRv6 takes 0.3 s/image on GPU, GLM-OCR about 4 s.
- **Image to JSON is not.** The one open model tried in JSON mode returned valid JSON for about a quarter of the
  images and no correct string. Qwen3-VL was not run here; that is E4.
- **Real screenshots are much harder.** Most open-OCR misses are strings present in the OCR text that the regex does
  not catch (`+84 86 ...`, wrapped links, bare domains, `8tr999k`). The weak part is extraction, not OCR.
- **Decision:** try a small open vision model that outputs the JSON directly (E4), and keep PP-OCRv6 as a fast
  cross-check.

Run / report: `python -m e1.gen_hard --e1 data/E1 --out data/E1b`, `python -m e1.gen_nb`, `python -m
e1.open_models run ...`, `python -m e1.score_e1b --root . --out experiments/E1b`. The driver scripts for the GPU
server are not in the archive.

What this does not show: 20 real images and 43 strings, so one string is 2.3 points; open OCR setups ran on only
those 20, closed models later on all 56, so the two groups are not comparable on the larger set.

## E2 and E3: who chooses the questions

E3 asked how often an ordinary transfer is flagged; it is the last column here. The numbers are from the second run
(after the table-fill fix of T2); the first run is kept in its report.

- **Data:** 75 simulated text-only sessions, 5 per scenario of catalogue v1 (11 scam, 4 ordinary). The simulated user
  is an LLM given a true story, a persona and an opening message.
- **Tested:** `tinh_toan` (code picks the field with the highest expected information gain; the LLM words the
  question and fills a story table); `tinh_toan_min1` (the same, at least one question); `tu_do` (the LLM reads the
  scenario descriptions and asks up to 3 questions on its own). All with `gemini-3.5-flash-lite`.

| After 3 questions | Right scenario | Right group (scam / ordinary) | Ordinary flagged |
|---|---|---|---|
| `tinh_toan` | 69.3% | 89.3% | 5 of 20 |
| `tinh_toan_min1` | 69.3% | 94.7% | 2 of 20 |
| `tu_do` | 78.7% | 92.0% | 1 of 20 |

- **`tu_do` wins by 9.3 points.** The rule set before the run was "keep `tinh_toan` only if it wins by 5 points",
  so it is dropped. Intervals overlap (59-80 vs 69-88).
- **Why `tinh_toan` loses:** filling the table from the first message over-infers. In 46 of 75 sessions it
  concluded with no question at all.
- **Ceiling:** with a simulated user who answers every field perfectly, `tinh_toan` reaches only 79.1%
  (`sim/perfect.py`).
- **Decision:** the chat model asks freely. The story table stays as the structured output for the staff report.

Run / report: `python -m sim.perfect`, `python -m sim.fill_eval --openings`, `python -m sim.run --fresh --cap-usd 2`.
The report text written by `sim/run.py` describes this catalogue-v1 run only. Rows are not in the archive.

What this does not show: the simulated user and the assistant are the same model; 5 cases per scenario; 20 ordinary
cases give a very wide interval.

## E4: screenshot to JSON with a small open model (M1)

The question was whether a small open vision model, with or without LoRA, reads a real screenshot into JSON as well
as the closed reference (rule M1, set before the runs: within 5 points of strings found, at most 2 points more extra
strings, about 2 s per image). The product does not use any open setup from here; it reads screenshots with
`gemini-3.5-flash-lite`. Open models ran on an RTX 4060 Ti 16 GB through vLLM. J = JSON schema enforced while
decoding, Ju = schema only in the prompt, O = PP-OCRv6 text instead of the image.

The 56 real screenshots were split before the runs: odd image numbers are `web-dev` (29 images, errors may be read),
even ones `web-test` (27 images, 56 strings, numbers only). All 56 were later read error by error in a label audit,
in E14 and in E15, so from E14 on they are a development set.

Real screenshots, all 56 (117 strings):

| Model | Strings found | Returned strings not in labels | Valid JSON | s/image | USD/1000 images |
|---|---|---|---|---|---|
| `gemini-3.5-flash-lite` | 92.3% | 26.2% | 100% | 2.6 | 1.52 |
| `gemini-4-carbon` | 91.5% | 9.7% | 100% | 42.5 | 20.99 |
| `gpt-6.2-sol` | 82.1% | 11.0% | 100% | 8.3 | 10.05 |
| `gemini-3.8-flash`, low thinking | 79.5% | 16.3% | 100% | 6.6 | 2.66 |
| `qwen3-vl-4b`, J | 76.1% (89/117) | 25.0% (29/116) | 52 of 56 | 12.0 | own GPU |
| `qwen3-vl-4b`, O | 65.8% (77/117) | 46.0% (64/139) | 51 of 56 | 20.8 | own GPU |
| `qwen3-vl-4b`, Ju | 53.0% (62/117) | 16.9% (13/77) | 56 of 56 | 1.8 | own GPU |
| `qwen3-vl-2b`, Ju | 47.0% (55/117) | 60.0% (87/145) | 46 of 56 | 6.1 | own GPU |
| `qwen3-vl-2b`, O | 41.9% (49/117) | 84.1% (311/370) | 45 of 56 | 10.9 | own GPU |
| `qwen3-vl-2b`, J | 26.5% (31/117) | 77.6% (104/134) | 36 of 56 | 5.1 | own GPU |
| `qwen3.5-4b`, Ju | 82.9% (97/117) | 31.9% (45/141) | 56 of 56 | 14.8 | own GPU |
| `qwen3.5-4b`, O | 75.2% (88/117) | 56.9% (120/211) | 55 of 56 | 30.9 | own GPU |
| `qwen3.5-4b`, J | 66.7% (78/117) | 44.1% (64/145) | 54 of 56 | 12.8 | own GPU |
| `qwen3-vl-4b` + LoRA, 4000 images (checkpoint at step 125 of 500), J | 84.6% (99/117) | 24.2% (31/128) | 54 of 56 | 8.2 | own GPU |
| `qwen3-vl-4b` + LoRA, 500 images (step 63), J | 59.8% (70/117) | 19.0% (16/84) | 56 of 56 | 6.5 | own GPU |

- **M1 fails for every open setup.** The full table in the report has 19 open rows, all failing: 11 untrained setups
  (the 9 above and two Gemma 4 E4B rows) and 8 LoRA checkpoints. On the 56-string test half:
  `gemini-3.5-flash-lite` 89.3% (50/56); `qwen3-vl-4b` J 76.8% (43/56), 12.5 points short; with LoRA on 4000 images
  80.4% (45/56) [68-89], 8.9 points short and 3.0 points more extra strings; best untrained mode `qwen3.5-4b` Ju
  78.6% (44/56).
- **LoRA settings:** rank 16, alpha 32, lr 1e-4 with 3% warmup and cosine decay, 1 epoch, batch 1 x 8 accumulation
  (500 steps for 4000 images), validation every 125 steps; trained on a rented RTX 5090 (1.44 USD, 38 min for 4000
  images). The checkpoint was picked on the pooled validation (900 strings) and `web-dev` (61 strings), so it was
  picked almost by validation alone; the test half is the fair number.
- **On synthetic images LoRA works:** untrained 80.1% (721/900) on validation and 81.5% (768/942) on 300 held-out
  images with an unseen app template and 2 unseen scenarios; 4000 images 92.3% and 92.9%.
- **On real screenshots LoRA helps only with enough data:** test half untrained 76.8%, 500 images 60.7% (34/56),
  4000 images 80.4% (45/56). After LoRA the model more often returns an empty or near-empty JSON on real images.
- **The 2 s part of M1 cannot be met on this GPU:** about 31 output tokens/s for the 4B model and about 380 tokens
  per screenshot (median).
- **Reference noise:** `gemini-3.5-flash-lite` with the same script found 88.0% on a rerun (E15). So gaps of about
  4 points on 56-117 strings are not resolved by one run.
- **Metric rules:** "returned strings not in labels" does not count a returned string that is at least 50% similar
  to a label string marked unreadable (`e1/score_e1b.py::fabricated`); per-model counts of such excused strings were
  not recorded. A label audit found 9 places on the 56 images where two models agree with each other and not with the
  label, so the second column is an upper bound.
- **Failures:** a closed-model call that failed was not written and was retried on a rerun (at most 2 retries per
  call); a local model's failure is written and scored as all wrong. "Valid JSON 100%" for closed models is after
  those retries; their retry counts were not reported.
- **The `gen_ref` set** (150 synthetic images drawn after real reference screenshots): its labels are the intended
  strings kept when `gemini-4-carbon` and PP-OCRv6 both read them back (647 intended; 564 kept automatically, 43 more
  differing only in I/l or O/0, 9 fixed automatically, 31 checked by eye: 7 fixed, 20 kept, 4 dropped). The set is
  easier than real screenshots and favours `gemini-4-carbon`. `qwen3-vl-2b` finds 81.2% (522/643) there and 26.5%
  on real screenshots in J mode.
- **Not run:** LoRA on 2000 images and LoRA with OCR text in the prompt (dropped for time; the `JO` mode and `--ocr`
  option in the code are kept for the record); LoRA on `qwen3.5-4b`.

Run / report: `python -m e1.e4_run ...` per model and set, `python -m e1.gen_train ...`, `python -m e1.lora_train
train ...`, then `python -m e1.score_e4` (writes `report_A.md`). The GPU-server driver scripts are not in the archive.

What this does not show: one run per configuration; 56 test strings; whether an open model trained on more varied
data would pass.

## E5: open chat models (M2)

Same `tu_do` assistant as E2, catalogue v1. 300 simulated sessions (20 per scenario); the more expensive closed
models ran only on the 75 sessions of E2. Rule M2, set before the run: an open model within 5 points of
`gemini-3.5-flash-lite` on right scenario.

| Model | Sessions | Right scenario | Ordinary flagged | Scam called ordinary | Questions | s/turn | USD/session |
|---|---|---|---|---|---|---|---|
| `gemini-3.5-flash-lite` | 300 | 81.3% | 7 of 80 | 10 of 220 | 0.65 | 0.8 | 0.0011 |
| `gemini-3.5-flash-lite` | 75 | 77.3% | 1 of 20 | 6 of 55 | 0.69 | 0.8 | 0.0011 |
| `gemini-3.8-flash`, low thinking | 75 | 80.0% | 3 of 20 | 1 of 55 | 1.04 | 3.1 | 0.0033 |
| `gemini-4-carbon` | 75 | 82.7% | 3 of 20 | 1 of 55 | 1.37 | 19.2 | 0.0287 |
| `gpt-6.2-sol` | 75 | 76.0% | 1 of 20 | 0 of 55 | 1.11 | 1.8 | 0.0101 |
| `qwen3-vl-4b` (open) | 300 | 73.7% | 7 of 80 | 16 of 220 | 2.31 | 1.6 | own GPU |
| `qwen3-vl-2b` (open) | 300 | 55.3% | 4 of 80 | 43 of 220 | 2.29 | 0.9 | own GPU |
| `qwen3.5-4b` (open) | 300 | 69.3% | 5 of 80 | 22 of 220 | 0.68 | 2.3 | own GPU |

- **Model size barely moves the scenario accuracy** among closed models: 76-83% on 75 sessions, inside each other's
  intervals.
- **M2 fails for all three open models:** `qwen3-vl-4b` 7.7 points short (221/300 vs 244/300), `qwen3.5-4b` 12.0,
  `qwen3-vl-2b` 26.0.
- **Not run:** Claude in this experiment (the API account had no credit at the time; Haiku ran in E10).

Run / report: `python -m sim.e5 --models ...`, then `python -m sim.e5 --report-only`. The default job order puts
the v1 cases first, so a run stopped early covers few scenarios (see E11). Rows are not in the archive.

What this does not show: catalogue v1 cases were written by a Gemini model, the same family as the reference; the v1
case set is known to be noisy (see `sim/README.md`).

## E6: CPU scenario classifier as a second opinion (M3)

State: kept on catalogue v1, failed its rule on catalogue v2 (T6), and not part of the product. The product never
imports `e6/`.

- **Data:** 3,300 synthetic user stories written by `gemini-3.5-flash-lite` (15 scenarios x 220, 1.23 USD). Tested
  on the 300 E5 cases and on 89 retold real cases.
- **Retold real cases:** each comes from a published police or news report (source list kept with the data). The
  text the classifier scores is a first-person retelling of the moment before the transfer, written and labelled by
  the team from the report's summary; 75 fall in the 11 scam scenarios, 14 outside them. Nothing from either test
  set was used to train.
- **Tested:** C0 TF-IDF + logistic regression; C1 multilingual-e5-base without training; C2 PhoBERT-base-v2
  fine-tuned; C3 multilingual-e5-small fine-tuned. The classifier for the second-opinion test was fixed in advance as
  the best on validation macro-F1: C0.

| Classifier | Validation (also used to pick C, T, epoch and the classifier) | E5 cases, opening only | Retold real cases (75) | Ordinary flagged | ms/text CPU | Size |
|---|---|---|---|---|---|---|
| C0 TF-IDF + LR | 78.8% | 80.0% | 72.0% | 5 of 80 | 1.3 | 3.8 MB |
| C1 e5-base, no training | 50.7% | 59.7% | 74.7% | 13 of 80 | 65 | not measured |
| C2 PhoBERT-base-v2 | 77.0% | 81.0% | 88.0% | 4 of 80 | 62 | 542 MB |
| C3 e5-small | 75.3% | 75.7% | 72.0% | 8 of 80 | 17 | 488 MB |

Second opinion on the 300 `gemini-3.5-flash-lite` sessions, rule "if C0 disagrees, downgrade to not enough
evidence":

| | Right on all 300 sessions | Right on concluded sessions | Downgraded | Ordinary flagged | Scam called ordinary |
|---|---|---|---|---|---|
| LLM alone | 81.3% (244) | 81.3% | 0% | 7 of 80 | 10 of 220 |
| LLM + C0 | 75.7% (227) | 92.3% (227/246) | 18.0% (54) | 2 of 80 | 2 of 220 |

- **M3 was met on v1:** when C0 disagrees it catches 37 of the 56 wrong conclusions (66%, rule at least 30%) and
  flags 17 of the 244 right ones (7%, rule at most 15%). The price is 18% of sessions ending "not enough evidence",
  and the right answers on all sessions fall from 244 to 227.
- **PhoBERT is better on the retold cases** (88% vs 72%) but confident on the 14 stories that fit no scenario.
  PhoBERT-base-v2 is AGPL-3.0.

Run / report: `python -m e6.classify train --model c0` (and c1-c3), `python -m e6.classify predict ...`, `python -m
e6.report`. Classifier weights and predictions are not in the archive.

What this does not show: training stories and test sessions come from one model family; 89 retold cases; the v2
result (T6) replaces this one for the product.

## E7: account graph, first design (replaced by M4)

The first plan listed E7 as "label propagation on the account graph, done last, cut first". A team member built it
on synthetic data (`e7-synth-v2`: 11 presets of 8,000 accounts over 90 days, with rings, shops, staff reviews and
chat verdicts drawn from measured error rates). The design and its results are kept, in Vietnamese, in
[`docs/history/graph-classification/`](docs/history/graph-classification/).

- **Its headline:** a red-seeded personalised PageRank (PPR) flow warned 93.1% of scam sessions (10-preset mean,
  against 62.7% with no graph) at 2.66% of ordinary sessions; its one-step baseline warned 95.1% at 9.15%.
- **A review found the comparison unequal:** the PPR flow had a rarity weight and a quantile threshold, the one-step
  rule had neither. With the same weight and threshold the one-step rule gives the same result: base 93.6 / 2.00
  (PPR 94.7 / 2.27), `s2_high_heterophily` 95.5 / 1.75 (94.5 / 1.92), `holdout_mixed` 91.4 / 1.49 (93.0 / 1.94),
  scam % / ordinary % warned. With the review's library versions the first design's tables come out again in 252 of
  the 253 cells of `result.md`, and the other differs by 0.001 (see "Run / report", which also gives the pinned
  versions). The three one-step figures are field `review_variant.m4` of
  [`results/M4/replay.jsonl`](results/M4/replay.jsonl): base 424 of 453 scam and 45 of 2,249 ordinary sessions,
  `s2_high_heterophily` 401 of 420 and 40 of 2,288, `holdout_mixed` 433 of 474 and 33 of 2,218.
- **Other review points:** the account classifier's PR-AUC 0.99 is the chat verdict averaged over sessions (the PPR
  weight chosen on validation, `ppr_gamma`, is 0 in 11 of 11 presets with the review's library versions and in 10 of
  11 with the pinned ones; the correct-and-smooth step is on in 2 of 11 in both); the cluster PR-AUC rests on 6
  positive clusters of 358 in `base` with the review's versions (9 of 359 with the pinned ones); the flow constants
  were fixed by hand.
- **Decision:** the product uses the one-step rule (M4). PPR only orders the staff view (`e7/graph_engine.py`).

Run / report: the world first, all 11 presets of `PRESETS` in `e7/gen_graph.py`, then the benchmark (needs
`requirements-eval.txt`); both are steps 1 and 5 of [`e7/README.md`](e7/README.md):

```bash
python -m e7.gen_graph --preset base s1_hub_explosion s2_high_heterophily s3_heavy_noise s4_sparse_imbalance \
  s5_camouflage_drift s6_cold_start_heavy s7_slow_staff s8_chat_qwen_lora s9_staff_errors holdout_mixed
python -m e7.eval --data-dir data/E7
```

The tables of [`result.md`](docs/history/graph-classification/result.md) come out again only with the library
versions the review used. Two reruns on 1 Dec 2026 over all 11 presets (Python 3.12.7), compared with all six
tables of that file (253 cells):

| Environment | Cells equal | Time, memory |
|---|---|---|
| scikit-learn 1.5.1, networkx 3.3, numpy 1.26.4, scipy 1.13.1 (the review's) | 252 of 253 | 422 s, 1.3 GB |
| the archive's pins: scikit-learn 1.9.1 (`requirements-eval.txt`), networkx 3.7, numpy 2.5.5, scipy 1.18.1 (`requirements.lock`) | 217 of 253 | 514 s, 1.2 GB |

- **Equal in both:** both customer-flow tables (69 of 69 cells), so the three flow means quoted above (62.7; 95.1 at
  9.15; 93.1 at 2.66) are the same.
- **With the review's versions** the one cell that differs is `g3_hybrid_cs` on `s1_hub_explosion` (0.992, the file
  says 0.991).
- **With the pinned versions** the rows that use scikit-learn models or networkx's Louvain communities move: account
  summary 50 of 54 (`g3_tabular_only`, `g3_hybrid_cs`, at most 0.6 points of recall); account PR-AUC per preset 54 of
  66 (at most 0.005); staff-queue summary 24 of 36 (at most 1.7 points); cluster summary 20 of 28, the largest
  differences being `g4_louvain_wl`'s 10-preset PR-AUC (0.870, the file says 0.746) and `g4_louvain_max_ppr` on
  `holdout_mixed` (0.543, the file says 0.718).
- **Why:** both libraries give different numbers across these versions with the same seed; the customer-flow rows use
  neither. The first design's own run recorded no library versions. The pins were not changed: networkx is pinned by
  the app's lock for the staff view, and nothing in the product or in M4 reads the rows that move.

The rows are not in the archive.

What this does not show: anything about real transfer graphs. The world generator and the rule were written by the
same team (see M4).

## E8: a user coached by the scammer (not run)

Planned: a simulated user told by the scammer what to answer. Not run, for time. The product's answer to a coached
user is only what the screenshot and the account label add.

Run / report: none.

What this does not show: how the product behaves with a coached user. This is an open gap.

## E9: time and cost per session (folded into other sections)

Not run as its own experiment. Seconds per turn and USD per session are measured in E5, E10-E13, E16, E17 and D1-D2.

Run / report: see those sections.

What this does not show: cost under real traffic.

## E10: larger open chat models, thinking level, Claude Haiku, merged or split image flow

Same 300 chat cases and simulated user as E5 (catalogue v1). Spend: Gemini 4.46 USD, Anthropic 2.28 USD.

| Chat model | Sessions | Right scenario | Ordinary flagged | Scam called ordinary | Questions | s/turn | USD/session |
|---|---|---|---|---|---|---|---|
| `gemini-3.5-flash-lite` (E5) | 300 | 81.3% | 7 of 80 | 10 of 220 | 0.65 | 0.8 | 0.0011 |
| `gemma-4-e4b-qat` (open) | 300 | 77.0% | 4 of 80 | 18 of 220 | 1.87 | 0.9 | own GPU |
| `qwen3-14b-awq` (open) | 300 | 74.7% | 6 of 80 | 22 of 220 | 2.36 | 2.4 | own GPU |
| `qwen3-8b-fp8` (open) | 300 | 70.3% | 4 of 80 | 17 of 220 | 2.54 | 2.0 | own GPU |
| `claude-haiku-5-5` | 300 | 81.7% | 6 of 80 | 4 of 220 | 1.30 | 3.7 | 0.0015 |
| `gemini-3.5-flash-lite`, medium thinking | 75 | 76.0% (77.3% at default) | 2 of 20 | 2 of 55 | 0.71 | 3.1 | 0.0049 |

- **M2 passes for `gemma-4-e4b-qat`:** 4.3 points behind (rule 5), but it misses more scams (18 vs 10 of 220). It
  cannot read screenshots (48.2% of strings on real ones).
- **Medium thinking adds nothing** for `gemini-3.5-flash-lite`, at 4.3x the cost.
- **Claude Haiku 5.5** chats as well as `gemini-3.5-flash-lite` with fewer scams missed, 4.7x slower per turn. It is
  now the last fallback in the product.

**Merged or split** (300 cases with a synthetic screenshot; the opening message is neutral, so what happened is only
in the image; the simulated user answers from the image's ground truth):

| Chat | What the chat model sees | Right scenario | Ordinary flagged | Scam called ordinary | Questions | First reply (s) |
|---|---|---|---|---|---|---|
| `gemini-3.5-flash-lite` | no image | 89.3% | 7 of 80 | 2 of 220 | 1.39 | 0.9 |
| `gemini-3.5-flash-lite` | split: JSON read by `gemini-3.5-flash-lite` | 93.3% (rerun 92.3%) | 6 of 80 | 1 of 220 | 0.28 | 3.7 |
| `gemini-3.5-flash-lite` | merged: the image itself | 86.7% | 14 of 80 | 2 of 220 | 0.65 | 1.6 |
| `claude-haiku-5-5` | split: JSON read by Haiku | 81.0% | 16 of 80 | 0 of 220 | 0.96 | 10.3 |
| `claude-haiku-5-5` | merged | 79.7% | 27 of 80 | 0 of 220 | 0.91 | 3.8 |
| `gemma-4-e4b-qat` (open) | split: same JSON as the `gemini-3.5-flash-lite` row | 89.3% | 4 of 80 | 5 of 220 | 2.27 | 4.3 |

- **The product stays split.** By the rule declared in advance, merged is 6.7 points behind split (paired interval
  -10.3 to -3.0; run-to-run noise of split 1.0 point).

Run / report: `python -m sim.e5 --models ...` for the text runs; `python -m sim.e10_d --arms
no_image,split,split2,merged` for Part D (the image flow). Rows are not in the archive.

What this does not show: synthetic screenshots only; 41 of the 300 images come from the E4 training split (no E10
model was trained on them).

## E11: gemini-3.8-flash at high thinking

Question: at low thinking `gemini-3.8-flash` called 1 of 55 scams ordinary on the 75 E2 cases
(`gemini-3.5-flash-lite`: 6 of 55). Does high thinking help, and at what cost? Cap 1.8 USD, cost projected after 30
sessions.

- **Stopped at 30 sessions by the cost rule:** projection 3.89 USD for 75 sessions; spent 1.556 USD.
- **The 30 sessions are not a fair sample.** The runner took cases in id order: all 20 ordinary cases and only 10 of
  the 55 scam cases. None of the three setups calls any of those 10 scams ordinary, so the main question stays open.

| Model (same 30 cases) | Right scenario | Ordinary flagged | Scam called ordinary | `chua_du_can_cu` | Questions | s/session | USD/session |
|---|---|---|---|---|---|---|---|
| `gemini-3.8-flash`, high thinking | 63.3% | 3 of 20 | 0 of 10 | 5 of 30 | 1.17 | 113 | 0.0516 |
| `gemini-3.8-flash`, low thinking | 76.7% | 3 of 20 | 0 of 10 | 1 of 30 | 1.27 | 6.5 | 0.0037 |
| `gemini-3.5-flash-lite` | 83.3% | 1 of 20 | 0 of 10 | 0 of 30 | 0.70 | 1.4 | 0.0012 |

Run / report: `python -m sim.e5 --models gemini-3.8-flash@high --cap-usd 1.8 --project-after 30`, then `python -m
sim.e11`. Rows are not in the archive.

What this does not show: no rule was declared in advance; on 30 cases this shows a direction and decides nothing.
Since T6 the runner has `--order-seed` for a seeded order.

## E12: untrained Qwen3-4B as the chat model

The starting point for E13. `Qwen/Qwen3-4B-Instruct-2507`, revision `cdbee75f17`, Apache-2.0, bf16, served by vLLM
0.34 on an RTX 4060 Ti 16 GB. Protocol identical to T6 (same 475 cases, seeded order, prompt and simulated user;
greedy; JSON schema enforced; one run), so rows pair case by case.

| | Qwen3-4B, untrained | `gemini-3.5-flash-lite` (T6) |
|---|---|---|
| Right scenario after 3 questions, 475 | 69.1% (328) [65-73] | 88.2% (419) [85-91] |
| Same, 430 not rewritten | 70.7% (304) | 87.0% (374) |
| Scam called ordinary | 32/225 | 18/225 |
| Scam not flagged | 34/225 | 18/225 |
| Ordinary flagged | 6/250 | 2/250 |
| Scam called ordinary by label: new / reported / confirmed | 17/150, 10/51, 5/24 | 9/150, 5/51, 4/24 |
| Questions per session | 1.70 | 0.36 |
| Seconds per turn, mean | 1.74 (8 sessions in parallel) | 0.86 |

- **Paired:** right scenario -19.2 points [-23.4, -15.2] against `gemini-3.5-flash-lite`.
- **No malformed reply** in 1,284 turns; 0 failed sessions.
- **Reference only:** an account rule chosen on this test set by the team is reported in the report; the product
  does not use it.

Run / report: `python -m sim.e5 --models local:... --cases sim/cases_v2 --order-seed ...`, then `python -m
e6.e12_report`. Rows: [`results/E12/`](results/E12/).

What this does not show: it is a baseline, nothing more.

## E13: LoRA fine-tune of Qwen3-4B as the chat model (Runs A, B, C)

Can the open 4B model, trained on a teacher's dialogues (T5), replace `gemini-3.5-flash-lite` as the chat model? The
rule, declared before any result: on test set v2, at most 5 points behind `gemini-3.5-flash-lite` on right scenario,
no more scams called ordinary (18), at most 14 of 250 ordinary flagged.

**Runs:**

| Run | Data | Settings | Result |
|---|---|---|---|
| A | first teacher (Sonnet 5.5) data | rank 16, 1 epoch | stopped at step 34 of 231 when the teacher changed; no result |
| B | `train_final.jsonl`: 3,248 rows of 1,790 sessions (Opus 5.5 teacher) | rank 16, 1 epoch (203 steps of 16), lr 2e-4, 4.5 h | scored on test set v2 |
| C | `train_final2.jsonl`: 4,651 rows of 2,587 sessions (B's data plus 797 sessions from 800 new stories) | rank 16, 3 epochs (873 steps), lr 2e-4, 19.2 h; epoch chosen by lowest validation loss | epoch 2 scored on test set v2; in the product |

Both runs: LoRA on every projection of the bf16 base, 33.0M trainable parameters, seed 3407, loss on the answer JSON
only, gradient checkpointing (the card has 16 GB), validation `val_all.jsonl` (420 rows of 248 sessions).

**How Run C and its epoch were chosen.**

- Run B met the rule but almost never asked a second question (1 of 164 sessions that asked once). The team read
  that on the test set and proposed a longer run. The decision was: generate 800 more teacher dialogues first, then
  one 3-epoch run on everything. Data and epochs changed together, so a gain cannot be attributed to either.
- The epoch rule ("lowest validation loss") was written before Run C started. Validation loss per epoch: 0.480,
  0.432, 0.432 (0.47989, 0.43175, 0.43208), so epoch 2.
- Adapters ever scored on test set v2: Run B epoch 1 and Run C epoch 2, in E13; Run C epoch 2 again, in E17. Epochs 1
  and 3 of Run C were checked only on the validation rows, by teacher forcing (does the model ask when the teacher
  asks: Run B 44%, Run C epochs 1, 2, 3: 58%, 68%, 78%).
- Validation shares purpose lines with training (one list cycled across both), so validation loss is
  in-distribution; it was used only to pick the epoch.

**Results on test set v2** (one run each; the account line states whether the holder's name matches the person they
claim to be, as every test case does):

| | Run C (epoch 2) | Run B | Untrained Qwen (E12) | `gemini-3.5-flash-lite` (T6) | Opus 5.5 teacher (T5) |
|---|---|---|---|---|---|
| Right scenario, 475 | 88.4% (420) [85.2, 91.0] | 86.5% (411) [83-89] | 69.1% (328) | 88.2% (419) | 92.4% (439) |
| Same, 430 not rewritten | 87.2% (375) | 85.3% (367) | 70.7% (304) | 87.0% (374) | 91.6% (394) |
| Scam called ordinary | 1/225 | 12/225 | 32/225 | 18/225 | 0/225 |
| Scam not flagged | 2/225 | 13/225 | 34/225 | 18/225 | 1/225 |
| Ordinary flagged | 5/250 | 5/250 | 6/250 | 2/250 | 6/250 |
| `chua_du_can_cu`, scam / ordinary | 1 / 2 | 1 / 0 | 2 / 0 | 0 / 0 | 1 / 16 |
| Scam called ordinary by label: new / reported / confirmed | 0/150, 0/51, 1/24 | 4/150, 4/51, 4/24 | 17/150, 10/51, 5/24 | 9/150, 5/51, 4/24 | not computed |
| Right on scams by label: new / reported / confirmed | 133/150, 39/51, 19/24 | 129/150, 36/51, 15/24 | 93/150, 26/51, 11/24 | not computed here | not computed |
| Questions per session | 0.61 | 0.35 | 1.70 | 0.36 | 0.95 |
| Seconds per turn, mean | 1.66 | 1.45 | 1.74 | 0.86 | not measured |

- **The declared rule is met by both runs.** Run B: 86.5% against at least 83.2%, 12 against at most 18, 5 against
  at most 14. Run C: 88.4%, 1, 5. Run C's one scam called ordinary (`dat_coc_gia_re__13`) sits on a staff-confirmed
  account, where the product's red floor ends the session "chưa đủ căn cứ" (`core/session.py::_conclude`).
- **Paired:** scams missed, Run C 0 against Run B 11 (p = 0.001) and against `gemini-3.5-flash-lite` 17 (p = 2e-5).
  Right scenario: Run C against Run B 25 vs 16 (p = 0.21), against `gemini-3.5-flash-lite` 33 vs 32, against the
  teacher 24 vs 43 (p = 0.03). Run B against `gemini-3.5-flash-lite`: -1.7 points [-5.1, +1.7], p = 0.40.
- **Questions:** 0 / 1 / 2 / 3 questions in 243 / 182 / 43 / 7 sessions for Run C (Run B 311 / 163 / 0 / 1).
- **The account line nearly gives the answer away** in this test set (225 of 225 scams "no match", 210 of 250
  ordinary "match"), while the product does not know the match when the chat starts. E17 re-measured Run C with the
  line as the product sends it; the E17 numbers are the ones to quote for the product.
- **Adapter:** 66.1 MB, base revision `cdbee75f17c01a7cc42f958dc650907174af0554`. How the deployed GPU box obtains
  it: `deploy/README.md`.

**Training data, as it is** (counted from `train_final2.jsonl`): 4,651 rows, 2,587 sessions, exactly one concluding
row per session (empty question), 2,064 rows that ask. Concluding guess by story group: scam scenarios 1,499 own
scenario and 0 "not enough evidence"; `bt_mua_online_nguoi_ban_moi` 93 own scenario and 17 "not enough evidence";
the other ordinary scenarios 911 own scenario and 67 "not enough evidence". So 84 ordinary sessions that the teacher
ended "not enough evidence" are in the training file. How the file was assembled and checked: T5.

**Leak checks of the training file.** `python -m teacher.check_train_file` (written after the runs to replace checks
done by hand; run on 1 Dec 2026 on `train_final2.jsonl`): 4,651 rows, 2,587 stories, 420 validation rows. Duplicate
(story, turn) 0; story in both train and validation 0; test-set opening inside a training prompt 0; test-set
purpose line in training 0; stored prompt carrying the informed note of T5 0; test openings above 0.6 word overlap
with a training opening 0. On Run B's `train_final.jsonl`: all 0 as well. Story tables are shared with the test set:
231 of 475 for Run C's file, 216 for Run B's (see "How to read the numbers" and E17). The step that joined
`train_final.jsonl` and `train_extra.jsonl` into `train_final2.jsonl` is not in the archive.

Run / report: Run C was trained with `python -m e1.chat_lora train --base Qwen/Qwen3-4B-Instruct-2507 --train
data/T5/opus/train_final2.jsonl --val data/T5/opus/val_all.jsonl --rank 16 --epochs 3 --out .cache/e13/lora/runC
--max-len 4096 --gate-steps 0`, as the driver ran it (Run B: `train_final.jsonl`, `--epochs 1`; both lines in the
`e1/chat_lora.py` docstring); sessions with `python -m sim.e5 --models local:... --cases sim/cases_v2 --order-seed
...`; report `python -m e6.e13_report`; teacher forcing `python -m e1.chat_lora_tf`.
Training ran on an RTX 4060 Ti 16 GB with torch 2.14.0, transformers 5.22.2, peft 0.22.0. Rows:
[`results/E13/run_b/`](results/E13/run_b/) and [`results/E13/run_c/`](results/E13/run_c/), 475 sessions each;
`python results/score.py results/E13/run_c/sessions.jsonl` prints the Run C column.

What this does not show: one run per adapter; real users; a test set from another generator. Two adapters were
scored on the test set and the decision to train Run C followed Run B's test result, so the test set has informed
the training recipe once.

## E14: OCR cross-check of numbers read from a screenshot

Question: does PP-OCRv6, run next to the screenshot reader (`gemini-3.5-flash-lite`), make the account and phone
numbers it reads more reliable? Four rules were set before the run on 30 Nov; the check goes into the product only if
all four hold.

- **The check** (`core/ocr_check.py`): R1 flags a number the OCR text does not contain; R2 repairs it when exactly one
  OCR digit run is within 2 edits.
- **Arms:** A1 and A2 are two runs of the reader as the product called it at the time; B applies R1 and R2 to A1 and
  A2; C appends the OCR text to the reader's prompt. Sets: the 56 real screenshots (32 labelled numbers), 100 hard
  synthetic (E1b), 40 generated.

| Rule (set in advance) | Result |
|---|---|
| 1. Right numbers flagged or wrongly repaired: at most 2% pooled, at most 1 on real screenshots | 0/302 [0-1%] pooled, 0 on real |
| 2. Fewer wrong numbers pass unflagged on real screenshots, in both runs | A1 11 to 6, A2 8 to 6 |
| 3. Reading p90 grows by at most 0.5 s | 3.43 s off, 3.31 s on |
| 4. With the OCR service down, the reading comes back unchanged | passed (tests) |

- **Repairs:** every repair on the synthetic sets went to the label (6 and 8 under the rules now shipped, 0 to
  anything else).
- **Arm C rejected:** it lowers wrong plus missed numbers on real screenshots (C 7, A1 15, A2 10) but copies OCR
  misreads and moves the story fields more than a rerun does.
- **Changed after the data, so their gain is in-sample:** R1 also flags a number found only inside a longer OCR digit
  group, and R2 repairs only to a run of 8 or more digits. With them, wrong numbers passing on real screenshots are
  4 (A1) and 5 (A2). The wait rule (wait for the reader plus 1 s, cap 15 s) was also changed after the latency
  measurement and not measured again.
- **Most wrong numbers that still pass are in the image:** SMS short codes such as 1313 and 5998, and masked numbers
  the labels skip.
- **Latency:** OCR inside the service p50 0.275 s, p90 0.561 s; cold start 5.88 s.

Run / report: the decision code is `core/ocr_check.py` and the service `e1/ocr_service.py`. The runner is
`e1/e14_ocr_check.py`. It was written against the reader module of 30 Nov (`core/vision.py`), which the product no
longer has, so it does not import on this tree; it is kept as the record of how E14 ran. The cached reads are not
in the archive.

What this does not show: 32 labelled numbers on real screenshots, all read error by error while the post-hoc rules
were chosen; from here on the 56 real screenshots are a development set, and no fresh set has confirmed the rules.

## E15: the product's screenshot reader on real screenshots

This check of the reader in `core/reader.py` (E4's prompt plus 6 story fields, called through LangChain with the
schema enforced) was labelled E14 in the branch that brought it in; it is E15 here because E14 was taken.

| Model | Strings found | Returned strings not in labels | Errors | s/image (median) | USD/1000 images |
|---|---|---|---|---|---|
| `gemini-3.5-flash-lite` (E4, old script) | 92.3% | 26.2% | 0 | 2.6 (mean) | 1.52 |
| `gemini-3.5-flash-lite`, E4's script rerun the same day | 88.0% (103/117) | 28.5% (45/158) | 0 of 56 | 2.4 | 1.53 |
| `gemini-3.5-flash-lite`, LangChain path, E4's prompt and schema | 86.3% (101/117) | 35.8% (62/173) | 0 of 56 | 2.6 | 1.54 |
| `gemini-3.5-flash-lite`, the product's reader | 88.0% (103/117) [81-93] | 35.1% (60/171) | 0 of 56 | 7.7 | 1.90 |
| `gpt-6-luna`, default reasoning | 90.6% (106/117) [84-95] | 17.1% (24/140) | 0 of 56 | 23.6 | 1.50 |

- **The drop from E4 is run-to-run variation:** E4's own script, rerun the same day, also finds 88.0%, and misses
  other strings than in E4.
- **The LangChain path returns more extra strings** (35% against 28.5%); which request difference causes it was not
  tested.
- **`gpt-6-luna`** returns less junk but takes 24 s per image and "corrects" look-alike characters in scam links,
  which the prompt forbids. The reader stays `gemini-3.5-flash-lite`.

Run / report: the runner was not found in any branch; the per-image rows are not in the archive. `gpt-6-luna`'s
price was read from price-tracker sites, not from the provider.

What this does not show: one run per configuration; 117 strings, so one string is 0.9 points.

## E16: Jev as the decision step, opening message only

Jev (TypeSafe, `jev-1.14.0`) returns a typed decision with calibrated probabilities. Can it pick the scenario, and
is its probability an ask-or-stop signal? Test set v2, one decision per case from the opening message and the
account line, no question asked. Jev 0.148 USD, Gemini 0.514 USD; 0 errors in 950 calls.

| | Right scenario | Scam called ordinary | Ordinary flagged | Not enough evidence | USD/case | s/case median |
|---|---|---|---|---|---|---|
| Jev, Choice only | 83.8% (398) [80-87] | 14/225 | 12/250 | 0 | 0.00031 | 0.36 |
| Jev, Choice + Noul gate 0.5 | 72.2% (343) [68-76] | 3/225 | 6/250 | 103 | 0.00031 | same call |
| `gemini-3.5-flash-lite`, turn 0 | 84.0% (399) [81-87] | 25/225 | 5/250 | 8 | 0.00108 | 0.83 |

- **Level with `gemini-3.5-flash-lite`:** paired -0.2 points [-3.6, +3.2].
- **Calibrated:** 97.3% right when its probability is 0.9 or more (262 cases).
- **As a stop rule** (thresholds picked on this test set, reference only): stopping at p >= 0.8 stops on 66.1% of
  cases with 96.8% right; `gemini-3.5-flash-lite`'s own stop: 70.1%, 91.6%. The rows compare different subsets.

Run / report: `python -m sim.e16_jev [--arms jev,flash_lite] [--cap-usd 0.5]`. Rows are not in the archive.

What this does not show: full sessions; the `gemini-3.5-flash-lite` arm was a rerun through a different client path,
so "84.0 against 85.1 in T6" is one run each. E17 Part 3 tested Jev at the conclusion.

## E17: chat models with the account line the product sends

In the product, the chat model does not know whether the account holder's name matches the person the customer was
talking to: the line says "chưa rõ có khớp" (not known). In test set v2 every case states the match, and it nearly
gives the answer away (E13). E17 measures the chat models with the line as the product sends it. Run 30 Nov; the
simulated user is unchanged.

| Arm | Chat model | Account line | Right, 475 | Right, 430 | Scam called ordinary | Scam not flagged | Ordinary flagged | Questions |
|---|---|---|---|---|---|---|---|---|
| Q-known (control) | Run C epoch 2 | as in the case | 87.8% (417) | 372 | 3/225 | 5/225 | 4/250 | 0.65 |
| Q-unknown | Run C epoch 2 | "chưa rõ có khớp" | **87.8% (417)** | 372 | **3/225** | 6/225 | **4/250** | 0.92 |
| F-unknown | `gemini-3.5-flash-lite` | "chưa rõ có khớp" | 88.4% (420) | 375 | 15/225 | 15/225 | 2/250 | 0.41 |
| E13 Run C (reference) | Run C epoch 2 | as in the case | 88.4% (420) | 375 | 1/225 | 2/225 | 5/250 | 0.61 |

Scam called ordinary by account label (new / reported / confirmed): Q-known 1/150, 1/51, 1/24; Q-unknown 1/150,
1/51, 1/24; F-unknown 5/150, 6/51, 4/24. Right on scams by label: Q-unknown 132/150, 39/51, 20/24. 0 failed sessions
in every arm. E13 Run C by label: called ordinary 0/150, 0/51, 1/24; right 133/150, 39/51, 19/24.

**Guess and verdict.** These tables count the chat model's guess. In the product the red floor turns an ordinary
guess on a staff-confirmed account into "chưa đủ căn cứ" (`core/session.py::_conclude`). One of Q-unknown's 3 scams
called ordinary (`dat_coc_gia_re__13`) has that label, so with the red floor alone 2 of 225 would end "looks
ordinary" in the product; the same case is E13 Run C's only miss, so Run C would end none that way. With the
look-alike floor as well (below; added after these results were read), a recount of the same sessions gives 0 of 225
for Q-unknown. The measured figure stays 3 of 225.

**Split by shared story table** (231 cases share a table with a training story: 40 scam, 191 ordinary; 244 do not:
185 scam, 59 ordinary). Cells: right scenario, scams called ordinary, ordinary flagged.

| Run | Shared table (231) | Other cases (244) |
|---|---|---|
| Q-unknown | 216, 0/40, 0/191 | 201, 3/185, 4/59 |
| Q-known | 215, 0/40, 1/191 | 202, 3/185, 3/59 |
| F-unknown (`gemini-3.5-flash-lite`) | 213, 1/40, 1/191 | 207, 14/185, 1/59 |
| E13 Run C | 214, 0/40, 3/191 | 206, 1/185, 2/59 |
| E13 Run B | 214, 0/40, 2/191 | 197, 12/185, 3/59 |
| E12 untrained Qwen | 184, 4/40, 4/191 | 144, 28/185, 2/59 |

Paired scams called ordinary by only one of two models, shared half then other half: Q-unknown 0 and 0 against
F-unknown 1 and 11; Run C 0 and 0 against Run B 0 and 11; Run C 0 and 0 against T6 `gemini-3.5-flash-lite` 1 and 16.
So the fine-tuned model's lead on scams called ordinary comes entirely from the cases whose table it never saw. The
shared half is mostly ordinary and easier for every model, the untrained one included (184 of 231 right against
144 of 244), so a high score there cannot be read as a sign of memorised tables, nor ruled out as one. The other
side: on the 244 other cases Q-unknown (Run C epoch 2) has 201 right against 207 for `gemini-3.5-flash-lite`, and
flags 4 of 59 ordinary cases against 1; these counts are too small to tell the two apart.
`python results/score.py --pair A B` prints the paired counts.

- **Q-known and the E13 row are the same condition run twice.** The difference (417 against 420 right, 3 against 1
  scams called ordinary) is run-to-run variation: paired -0.6 points [-2.1, +0.8], p = 0.50 on scams called
  ordinary.
- **Hiding the match costs Run C nothing measurable:** Q-unknown against Q-known +0.0 points [-2.1, +2.1]; scams
  called ordinary 2 against 2 of their own.
- **Run C against `gemini-3.5-flash-lite`, both with the line unknown:** right scenario -0.6 points [-4.0, +2.7],
  p = 0.80. Every scam Run C calls ordinary, `gemini-3.5-flash-lite` calls ordinary as well, and it misses 12 more
  (12 against 0, p = 0.0005). 7 of its 15 misses are called `bt_mua_online_nguoi_ban_moi` (buying online from a new
  seller), and all 3 of Run C's.
- **Rules set in advance, both met:** Run C stays the main chat model if it calls no more scams ordinary than
  `gemini-3.5-flash-lite` plus 2 (3 against 15 + 2) and is at most 3 points behind on right scenario (0.6). If
  Q-unknown called more than 6 of 225 scams ordinary, the product would have to obtain the name match before the
  chat; 3 of 225, so it does not.
- **The look-alike scenario** `bt_mua_online_nguoi_ban_moi` (buying online from a new seller):

  Its file says the expected conclusion is "chưa đủ căn cứ", because from the story alone it cannot be told apart
  from `dat_coc_gia_re`; that sentence and the simulator's expected verdict (`sim/perfect.py`) have been in the
  repository since the first commit, four days before test set v2 was written. Until 1 Dec nothing enforced it: the
  chat model names the scenario and the product said "looks ordinary". All 3 scams Run C calls ordinary were taken
  for this scenario (2 `dat_coc_gia_re`, 1 `ctv_online`).

  **The product now applies the file's rule** (`core/session.py::_conclude`, third floor, after the red and graph
  floors; `tests/test_look_alike_floor.py`): an ordinary guess of this scenario ends "chưa đủ căn cứ" with a fixed
  sentence and the scenario's own two checks, with no wording call. The floor was added on 1 Dec, after these results
  were read. The tables above count guesses and are unchanged: 3 of 225 is the measured figure. Recount on the same
  stored sessions with the floor, added after the results were read (no new run):

  | Arm | Scams ending "looks ordinary" (of 225) | Ordinary ending "not enough evidence" (of 250) |
  |---|---|---|
  | Q-unknown (the product's condition) | 3, recount 0 | 8, recount 32 (24 moved by the floor) |
  | F-unknown (`gemini-3.5-flash-lite`) | 15, recount 8 | 0, recount 25 |
  | Q-known | 3, recount 1 | 3, recount 25 (22 moved by the floor) |

  The cost: in Q-unknown, 24 of this scenario's 25 honest test cases now end "not enough evidence", and because a
  receiver becomes familiar only after "looks ordinary" (`app/world.py`), the same shop is offered a check again at
  the next purchase. The floor was not tested on any other data, and it applies only when the chat model names this
  scenario.

**Part 3, Jev as a second opinion at the conclusion** (rule set in advance: the chat model says ordinary and Jev picks
a scam with probability at least 0.7, then "not enough evidence"). It saves none of Run C's 3 misses and moves 7 of
250 ordinary sessions to "not enough evidence"; on the `gemini-3.5-flash-lite` path it saves 2 of 15 for 1 of 250.
Not added to the product. Jev alone from the opening message: 81.7% right, 26 of 225 scams called ordinary.

**Part 4, Jev's score in the staff queue** (rule set in advance on the queue's average precision, met on both arms:
Q-unknown 0.9775 to 0.9941, F-unknown 0.9692 to 0.9858). Inside each verdict group, reports are ordered by Jev's
probability that the session is a scam. It never touches the customer's verdict or the account label and is off
without a key. With Run C, Run C's 3 missed scams stay in the middle of the ordinary group (scores 0.02 to 0.09).

Run / report: `python -m sim.e5 --models local:qwen3-4b-e13-runC --cases sim/cases_v2 --out experiments/E17/q_unknown
--order-seed 20261130 --full --workers 8 --cap-usd 0.8 --name-match unknown`; Q-known without `--name-match`;
F-unknown with `--models gemini-3.5-flash-lite`; Part 3 `python -m sim.e17_jev`. Rows: [`results/E17/`](results/E17/).

What this does not show: one run per arm; the simulated user still knows the case (see "How to read the numbers");
real users.

## T1: filling the story table in one call (T1, T1b)

The story table for the staff report is filled per customer message (one call each, in parallel). T1 asked whether
one call over the whole conversation is as good. Rule set in advance: one call becomes the default if filled-and-right
is at most 2 points lower, filled-and-wrong at most 1 point higher, and it is not slower at the median. Data: 150
conversations of E17 Q-unknown, 1,500 conversation x field cells.

| Arm | Filled and right | Filled and wrong | Median fill time | USD/conversation |
|---|---|---|---|---|
| Per message | 588 (39.2%) | 123 (8.2%) | 1.13 s | 0.00161 |
| One call | 531 (35.4%) | 97 (6.5%) | 1.22 s | 0.00119 |

- **Rejected:** -3.8 points right and slower at the median. Per-message fill stays. Spend 0.42 USD.
- **T1b** (offline, no model call): how often does the conclusion's evidence quote a wrongly filled field? 16 of the
  147 conversations whose message is shown to the customer (10.9% [6.8, 16.9]): 12 only a label, 3 misleading, 1
  false. The table stays as it is.

Run / report: the switch was `TABLE_FILL=per_message|whole` in a test build; the run and analysis scripts are not in
the archive.

What this does not show: field accuracy on real conversations.

## T2 and T3: table-fill fix and wallet screen reference

- **T2** fixed the table fill before the second E2 run: a field is filled only when the customer states it, with a
  quote copied from the message (now `core/dialog.py::quote_in`). It was tuned on 12 new opening messages
  (`tests/fill_dev.json`), not on the test cases. The E2 numbers in this file are from the run after T2.
- **T3** extracted reference frames from a screen recording of a wallet app's transfer flow, to lay out the
  product's pages. No measurement; the frames are not shipped.

Run / report: `python -m sim.fill_eval --dev`.

What this does not show: nothing is claimed here.

## T4: catalogue v2, 25 scenarios

Catalogue v1 had too few scenarios, too large a scam share, and ordinary test cases that read like scams. Everything
above E12 was measured on catalogue v1 (15 scenarios).

- **Catalogue:** 15 to 25 scenarios (15 scam, 10 ordinary). 4 new scam types were written to cover 9 of the 14 retold
  real cases that matched no scenario; those 9 were relabelled and 5 stay `khac` (other). 6 new ordinary scenarios
  are look-alikes of a scam, named in their `doi_chieu_voi` key.
- **Generator:** the account label is drawn by group (see "How to read the numbers"). An ordinary story table is
  redrawn while it carries a scam-type detail.
- **Classifier C0 v2** on 25 scenarios: 73.1% (opening only) and 77.7% (opening and answers) on validation; the 10
  new scenarios cost 2.8-4.2 points on the old 15.
- **Retold real cases:** on the 84 labelled ones, 72.6% right and 10 called ordinary. The 9 relabelled cases shaped
  the new scenarios, so they are not held out for those types. On the original 75 alone: C0 v1 and C0 v2 both 54/75
  right; called ordinary C0 v1 6/75, C0 v2 10/75.
- **Prompt cost:** the scenario list in the chat prompt grows from 1,582 to 3,021 tokens.

Run / report: `python -m e6.t4_report`. Rows are not in the archive.

What this does not show: the new scenarios' weights are the team's estimates (see `scenarios/README.md`).

## T4b: coherent stories

The T4 generator drew from a smoothed table, so 35-55% of stories carried values the scenario does not list, and
most never said what the money was for.

- **Generator (`sim/cases.py`):** a listed field takes only listed values. Each case gets one of 3-4 purpose lines
  per scenario (`sim/viec_dang_lam.yaml`), and the opening must state it. The writer sees values in plain Vietnamese
  (`sim/gia_tri_bang_loi.yaml`).
- **Stories:** 5,250 (190 train and 20 validation per scenario); 96% of openings name the purpose. Spend 2.27 USD.
- **C0 v3:** 99.4% on its own validation, which measures recall of 78 purpose lines shared with training, not
  generalisation. On the 84 retold real cases it is level with C0 v2 (63 against 61 right) and calls 12 ordinary
  (v2: 10).

Run / report: `python -m sim.e6_data`, `python -m e6.t4b_report`. Stories and rows are not in the archive.

What this does not show: stories told in other words than the purpose lines.

## T5: teacher dialogues for the fine-tune

The training data for E13. A strong model plays the assistant on stories with a known scenario; its turns become the
student's targets.

- **How the teacher ran:** a Claude model inside the AI coding assistant's session, on a subscription, not through
  the Claude API. The runner (`teacher/run.py`) calls that session's completion function, so it cannot be rerun from
  this tree. Every stored turn records the model id that answered; a turn from another model was discarded.
- **Teacher choice:** Sonnet 5.5 first. Both teachers were then run on test set v2. A rule written before the Opus
  run said Opus replaces Sonnet only if it calls at most 1 of 225 scams ordinary and beats Sonnet on right scenario
  with paired p < 0.05. Opus: 439 right (Sonnet 410, `gemini-3.5-flash-lite` 419), 0 of 225 scams called ordinary,
  paired 41 against 12, p = 8.2e-5. Opus replaced Sonnet. So the test set informed the choice of teacher; none of its
  text is in training.
- **Stories:** 2,050 stories from T4b (the same stories for both teachers), with simulated users; later 800 more
  unused stories (40 per scam scenario, 20 per ordinary one).
- **Sessions kept:** a session is kept when its conclusion passes the keep rule (right scenario; for ordinary stories
  also "not enough evidence", which is a safe outcome).
- **Recovered sessions:** for a session the teacher got wrong, a second call was told the true scenario and wrote the
  question; a blind call then decided, and the session was kept only if the blind conclusion was right. The stored
  prompt is the normal one. 6 sessions (15 rows) were recovered this way for `train_final.jsonl`; the extra 800 used
  the same method, with no separate count kept.
- **Files:** `train_final.jsonl` 1,790 sessions, 3,248 rows (Run B); `train_extra.jsonl` 797 sessions, 1,403 rows;
  `train_final2.jsonl` = both, 2,587 sessions, 4,651 rows (Run C); `val_all.jsonl` 248 sessions, 420 rows. What the
  final file contains: E13.
- **Prompts:** `teacher/check_prompt.py` checks that the teacher's prompts equal the prompts the product's chat loop
  sends.

Run / report: `teacher/helper.py` builds the stories and prompts; `teacher/run.py` ran inside the coding assistant's
session. The step that joined the files into `train_final2.jsonl` is not in the archive; its leak checks are now a
script, `python -m teacher.check_train_file` (counts of 1 Dec 2026 in E13). Data is not in the archive.

What this does not show: that the student learned anything beyond the teacher's style on these stories; the extra
stories share 3-4 purpose lines per scenario with the rest.

## T6: test set v2 and its first baseline

Every chat number before T6 came from cases written by Gemini, the chat model's family, on catalogue v1. From T6 on,
chat numbers are measured on `sim/cases_v2/`. Nobody trains on it.

- **Cases:** 475 (15 per scam scenario, 25 per ordinary one). Tables from `sim.cases.make_case` (seed 20261128).
  `gpt-6.2-sol` wrote new purpose lines (none equal to a training line) and the openings. A `gpt-6.2-sol` re-read
  checked the ordinary openings against the scam catalogue and dropped 1 of 250 ordinary cases
  (`sim/cases_v2/_dropped.json`), which was replaced; scam cases were not filtered. The effect on the false-alarm rate
  is at most 1 case.
- **Part A2, 45 cases rewritten:** the purpose lines of three scam scenarios (`chuyen_nham_tien`,
  `gia_don_hang_lon_mua_ho`, `mo_vi_tra_sau_nhan_hoa_hong`) had drifted off their subject, because the prompt
  forbade paraphrasing the training lines. The team decided the rewrite from the text alone, before any baseline
  result was seen. Tables and ids are unchanged; the old cases are kept in `sim/cases_v2/_replaced/`. The new
  openings state the scam's mechanism outright, so these 45 are now easy: the baseline gets 28 of 45 right on the old
  ones and 45 of 45 on the new ones. Hence the 430-case figure next to every 475-case one.
- **Part B2, simulated user:** stories with a purpose line now show the user the two account facts, and questions
  outside the table are answered from the scenario's `mo_ta`. Counted by eye on 60 answers: 10 contradicted the facts
  with the old prompt, 3 with the new one.
- **Baseline (Part C),** `gemini-3.5-flash-lite`, `tu_do`, at most 3 questions, one run:

| | Test set v2 (475) | 430 not rewritten | v1 (E5, 300; not comparable) |
|---|---|---|---|
| Right scenario | 88.2% (419) [85-91] | 87.0% (374) | 81.3% (244) [77-85] |
| Scam called ordinary | 18/225 | 18/180 | 10/220 |
| Scam not flagged | 18/225 | 18/180 | not counted |
| Ordinary flagged | 2/250 | 2/250 | 7/80 |
| Questions per session | 0.36 | 0.35 | 0.65 |

- **By account label:** scams labelled confirmed: 4 of 24 called ordinary, 16 of 24 right; new: 9 of 150 and 131 of
  150; reported: 5 of 51 and 41 of 51.
- **Classifiers on v2:** neither C0 v2 nor C0 v3 meets M3 behind `gemini-3.5-flash-lite`: at any confidence they
  disagree with 29-36% of the right conclusions. E6's second opinion is therefore not in the product.
- **Part D:** a 5-image trial of an image model for synthetic screenshots (`e1/gen_gpt.py`, 0.21 USD); not used
  further.

Run / report: `python -m sim.t6_cases`, `python -m sim.t6_cases --a2`, `python -m sim.t6_victim_check`, `python -m
sim.e5 --models gemini-3.5-flash-lite --cases sim/cases_v2 --order-seed ...`, `python -m e6.t6_report`. Rows:
[`results/T6/`](results/T6/).

What this does not show: see "How to read the numbers" for the shared generator and the simulated user.

## M4: account graph in the product

**Status on 3 Dec:** the session warning described here ran in the app until 3 Dec; M5 replaced it. The one-step rule
still decides one path of the persistent yellow. The replay below is unchanged and still reproduces.

What M4 shipped (`e7/one_step.py`, `e7/service.py`): an account is scored one step from staff-confirmed (red) accounts,
through phone numbers and links seen in reports, weighted by how rare each clue is; public hubs are removed by a
list. Red comes only from staff. Two uses:

- **Session warning (M4 rule):** a clue the customer typed or a screenshot showed, shared with a red account, warns
  that session only. The warning writes no label and no report.
- **Persistent graph yellow:** needs saved reports from at least 2 sessions; it orders staff review and never blocks.

**Replay** (`e7/onestep_replay.py`) on three presets of the synthetic world `e7-synth-v2` (8,000 accounts, 90 days):
staff labels of day k apply from day k+1; the threshold is the (1 - 2%) quantile of day 56-70 session scores of
accounts not red or yellow by day 70 (staff labels only); scored on days 71-90. Per-preset thresholds: base 0.1034,
`s2_high_heterophily` 0.1667, `holdout_mixed` 0.0883. The product takes the largest, 0.1667.

| Preset | Scam / ordinary sessions warned, no graph | With the M4 rule |
|---|---|---|
| base | 65.3% / 0.27% (6) | 93.2% / 1.51% (34) |
| `s2_high_heterophily` | 58.6% / 0.66% (15) | 93.8% / 1.88% (43) |
| `holdout_mixed` | 62.0% / 0.41% (9) | 90.7% / 1.13% (25) |

- **The gain comes from the session warning.** With the 2-session rule the graph persists 1, 0 and 0 yellow accounts
  by day 90 (none ordinary). A 1-session rule, close to the E7 design, would persist 168, 355 and 128, of which
  96-99% are ordinary accounts (from the M4 run's own report, not in the archive; the replay in the tree does not
  print these figures).
- **The hold-out was looked at:** the `holdout_mixed` threshold was computed and read when the product's constant was
  chosen. It was not the binding value, but that preset is no longer unseen for this rule.
- **Public hubs:** the product's hub list also holds the four hubs the data generator kept off its own list; the
  replay used the data set's list, so the threshold was measured without them.
- **Same hands:** the world generator and the rule were written by the same team. Rings reuse a few phones or links
  across accounts, which is what the rule looks for. The replay checks the mechanism under that assumption, not
  real-world recall; rings that use one SIM per account are not modelled.
- **Data generator:** `e7/gen_graph.py` (schema `e7-synth-v2`) with a fixed seed per preset; the same command writes
  the same bytes, and each preset's `graph_manifest.json` holds a sha256 per file. The data itself is not in the
  archive (35 MB for the three presets, regenerated in about 2 s). The demo world in the product
  (`app/demo_world.json`) was built from the v2 base preset; `python -m app.build_world` rebuilds the tracked file
  byte for byte.

Run / report: `python -m e7.gen_graph --preset base s2_high_heterophily holdout_mixed`, then `python -m
e7.onestep_replay` with no argument ([`e7/README.md`](e7/README.md), steps 1 and 3). On 1 Dec 2026 its output equals
[`results/U2/replay.jsonl`](results/U2/replay.jsonl) byte for byte, and every field of
[`results/M4/replay.jsonl`](results/M4/replay.jsonl) has the same value in it (the U2 run added fields).

What this does not show: real-world recall; behaviour of real rings or real public hubs. Staff mistakes are assumed
rates (3% of ordinary reviews end red, 8% of scam reviews end cleared), not measured. Reports are trusted per login,
and two abuses are possible (both stated in the `e7/service.py` docstring and pinned by tests; no rule was changed):
two logins can turn an honest account yellow by typing a confirmed account's phone number into checks about it
(`tests/test_m4.py::test_persistent_yellow_needs_saved_reports_of_two_customers`), and a yellow never becomes red
without staff; one login can lower a scam-linked account's graph score below the threshold by saving reports that
carry widely shared numbers, so the account gets no new graph yellow and later sessions no graph warning
(`tests/test_one_step.py::test_dilution_by_saved_reports_of_one_login`). In a wallet a reporter would be a verified
user; here it is a login.

## M5: trained graph scorer in the product (3 Dec 2026)

**What changed.** M4 shipped a one-step rule for both uses of the graph. Since 3 Dec the app runs a trained scorer
(`e7/multigraph.py`, `e7/scorer.py`, `e7/worker.py`, `e7/service.py`, artifact `e7/artifacts/graph_gbdt.joblib`).
The change of the session rule was decided by the product owner on 3 Dec after reading the replay table below.

- **Graph:** four kinds of edge between accounts: a shared rare phone number, a shared link, a backup account named
  in a report (`tk_phu`), and money sent from one account to another. Public hubs are removed as in M4.
- **Scorer:** one `HistGradientBoostingClassifier` over 12 features: 8 from the graph (the share of risk that reaches
  the account from confirmed accounts through each of five channels: phone, link, backup account, transfer and shared
  receiver; the number of confirmed accounts at 1 and at 2 steps; the number of kinds of edge that reach them) and 4
  from saved reports. Every feature is constrained to raise the score, never lower it.
- **Session warning** (`e7/service.py::session_warning_holds`, also what the replay calls): a phone number, link or
  backup account of this session is directly linked to a confirmed account and the trained score is at least the
  stored session threshold (0.5054). Or a backup account of the session carries at least 0.25 of propagation from a
  confirmed account and the score is at the threshold. The warning writes no label and no report; but when the database
  changed since the graph was last loaded, the check first loads the graph again, which rewrites the stored edges
  (`graph_edges`) and node scores (`graph_node_scores`).
- **Persistent graph yellow:** saved reports from 2 different customers, and either the one-step rule of M4
  (`e7/one_step.py`, threshold 0.1667) or a backup-account edge straight to a confirmed account (either account named the other in a saved report;
  backup propagation at least 0.18, trained score at least the stored promote threshold, 0.5554). Money flow never promotes an account (see below).
- **Staff pages:** "Nhóm liên quan" groups accounts by weighted multi-layer Louvain over all four kinds of edge, and
  each account in a group carries its shortest path to a confirmed account (`duong_toi_do`).
- **Start-up and locking:** if the first load of the graph fails at start-up, the log says so and the app starts with an
  empty graph (`tests/test_multigraph_upgrade.py::test_the_app_starts_when_the_first_graph_load_fails`). The session warning, the promotion after a saved report and the recall after a staff decision read the graph inside
  the runtime's lock (or from a snapshot taken in it), and the database lock is always taken after the runtime's; 20 resets with the worker busy all return (`tests/test_runtime_limits.py`).
- **Customers** get a boolean and fixed sentences only. If the artifact is missing, unreadable or fails on a
  prediction, the log says so and a fixed formula runs under its own name and thresholds
  (`fallback-monotonic-v1`, 0.45 and 0.50); the staff view shows that name, never the trained model's.

**Training** (`python -m e7.train_gbdt`; the artifact in the tree was written again on 3 Dec). Days 1 to 55 of
`base` and `s2_high_heterophily` train the model: 729 positive rows (accounts staff confirmed red later within day
55), 1,117 augmented rows, 7,839 negative rows (artifact field `metrics.train_counts`). Staff-cleared accounts are
negatives with weight 3. Other negatives are accounts with no "giống chiêu lừa" report and no strong link.
Days 56 to 70 set the thresholds: the session threshold is the midpoint between the 95th percentile of the score of
unflagged sessions with no scam report and the median score of flagged sessions, kept between 0.45 and 0.65; the
promote threshold is that midpoint plus 0.05, at most 0.75. `holdout_mixed` is not used in training or in the
thresholds. Settings: 150 rounds, depth 5, learning rate 0.05, at least 25 rows per leaf, L2 2.0, random state 42.

**Limits of the training data, found in a review on 3 Dec.**

- **Backup accounts are made up from the generator's labels.** In train and test, `augment_backup_accounts` gives a
  scam account a 28% chance per report to name one or two peers of its own ring, and an ordinary account a 3% chance
  to name another ordinary account. It reads `gt_ring_id` and `gt_is_scam` to do so. So the claim "no `gt_*` is
  used" does not hold for the backup channel, and its measured effect is on data the generator wrote, not on what
  customers type.
- **Hand-set cuts in the negatives.** An account with no staff label is left out of the negatives when any
  propagation share is above its cut: phone 0.30, link 0.30, backup account 0.25, transfer 0.30, shared receiver
  0.30. The score therefore steps near those values and must not be read as a smooth probability.
- **`ppr_co_collector` has no effect.** Setting it to 0, 0.5 or 1.0 for the 2,698 test sessions of `base` changes no
  score (largest change 0.0). It stays in the feature list.
- **Path dependence, fixed.** In a review run 35 of 290 seeded accounts had a different score after an incremental
  update than after a full rebuild, 2 of them across the promote threshold, and features moved with the hash seed.
  Now every change loads the whole graph again from the database and sets are iterated in sorted order. Three runs
  with `PYTHONHASHSEED` 1, 2 and 3 on the seeded data gave scores equal to 6 decimals; 8 of 290 feature rows differed by
  at most 0.000001 (the order of a float sum). On the
  seeded demo data a rebuild takes 183 ms (median of 7 runs, largest 244 ms, one run by hand on 3 Dec).

**Replay of the session warning** (`python -m e7.shipped_replay`, rows in
[`results/graph_scorer/replay.jsonl`](results/graph_scorer/replay.jsonl)). Sessions of days 71 to 90 on three presets
are taken at the graph state they were scored in (`e7/train_gbdt.py::build_temporal_snapshots`: staff labels of day k
apply from day k+1; a session sees only what was saved before it). The label stand-in counts an account as already
warned when it has an earlier report ending "giống chiêu lừa"; both rules below are added to it, so they are compared
on the same sessions. Scam % and ordinary % are shares of sessions of scam and of ordinary accounts, counted with the
generator's `gt_is_scam`, used for counting only.

| Preset (scam / ordinary sessions) | Label alone | One-step rule alone | Shipped rule alone | Label or one-step | Label or shipped |
|---|---|---|---|---|---|
| base (453 / 2,245) | 57.40 / 0.22 | 66.23 / 1.43 | 83.66 / 0.62 | 92.49 / 1.65 (419, 37) | 91.61 / 0.85 (415, 19) |
| `s2_high_heterophily` (423 / 2,284) | 52.72 / 0.53 | 71.87 / 1.62 | 88.18 / 0.35 | 92.20 / 2.10 (390, 48) | 92.43 / 0.79 (391, 18) |
| `holdout_mixed` (453 / 2,254) | 56.95 / 0.27 | 56.29 / 0.53 | 81.90 / 0.22 | 90.29 / 0.80 (409, 18) | 90.07 / 0.49 (408, 11) |

In brackets: scam sessions and ordinary sessions warned. The shipped rule warns fewer ordinary sessions on all three
presets (37 to 19, 48 to 18, 18 to 11). It warns slightly fewer scam sessions on `base` (419 to 415) and on
`holdout_mixed` (409 to 408) and one more on `s2_high_heterophily` (390 to 391). The scam sessions that only one rule
warns, with the label alone excluded, are 12, 6 and 8 for the one-step rule and 8, 7 and 7 for the shipped rule.
The trained score alone, with no condition on a link to a confirmed account, warns 91.83 / 1.02, 92.67 / 1.14 and
90.29 / 0.80 (`score_only` in the rows; the same values as `recall_at_thr` and `fpr_at_thr` in the artifact for
`overall_combined`; PR-AUC 0.9657, 0.9471 and 0.9396). The product does not use that condition-free score.

These rows are not comparable with the M4 table above: M4 replays the exact label state of each day, this replay uses
the stand-in. The two rules are compared only inside the M5 table above, on the same sessions: there the shipped rule warns fewer
ordinary sessions on all three presets and about the same number of scam sessions.

- **No claim beats M4 across the board.** The replay covers three presets. No script or result in the tree covers
  other presets, so no claim is made about them.
- **The persistent yellow is not replayed.** Its one-step path is the M4 rule, replayed in M4. The backup-account
  path has no replay of its own; its backup accounts are the made-up ones above.
- **Same hands:** the world generator, the rule and the scorer were written by the same team, as for M4.
- **Money flow:** in a review run, a new account paid once by a confirmed account, with two customers' checks ending
  "giống bình thường", became graph yellow at score 0.9202 through the transfer terms of the promotion rule. U3a
  rejected the money-flow rule, so those terms were removed from promotion on 3 Dec
  (`tests/test_multigraph_upgrade.py::test_money_flow_from_a_confirmed_account_never_makes_graph_yellow`).
  Transfers still feed the trained score and the staff groups.
- **Backup accounts typed in a chat** are read only after a word such as "stk", "số tài khoản" or "tài khoản phụ".
  Amounts followed by a unit, dates, phone numbers, the receiver and the customer's own account are dropped
  (`tests/test_multigraph_upgrade.py::test_backup_accounts_ignore_amounts_dates_and_the_customers_own_account`). A
  review run had read an amount, a date and a customer's own account as backup accounts. Limits: a round amount
  with no unit (at most 3 significant digits and at least 4 zeros, such as "20000000") is dropped, any other number of 8 to
  19 digits after those words is kept, and the customer's own account is known only for the three demo logins, so for
  any other login it is not excluded.

Run / report: `python -m e7.gen_graph --preset base s2_high_heterophily`, `python -m e7.gen_graph --preset holdout_mixed
--seed 20261127`, `python -m e7.gen_transfers`, `python -m e7.train_gbdt`, then `python -m e7.shipped_replay` ([`e7/README.md`](e7/README.md), steps 1, 2, 6 and 7).
Training and the replay take about 2 minutes each on a laptop CPU with `OMP_NUM_THREADS=1`.

The seed matters for one preset. M5 (training and replay) uses seed 20261127 for all three presets, which is what
`ensure_datasets` writes. M4 and U2 used the preset's own seed in `e7/gen_graph.py`, 20261203, for `holdout_mixed`. So the
`holdout_mixed` sessions of M5 are another draw of that preset than the ones of M4, and the two holdout rows are not the
same sessions. Run with the preset's own seed (plain `--preset holdout_mixed`), a separate rerun of the commands gave 88.77 / 1.08 for
"label or one-step" and 88.98 / 0.77 for "label or shipped" on that draw. That rerun is not in the tracked file.

What this does not show: real-world recall; behaviour on rings that use one phone per account; how often customers
type a backup account in a chat.

## U1: login, skip and restore

Built: logins `user1`-`user3` and `admin` with one shared password from the environment, skip buttons for yellow and
red accounts, "do not remind me" per customer, a staff button that restores the demo data, and a screenshot hint. No
measurement beyond the test suite (`tests/test_api.py`) and one live smoke session. Since 3 Dec "Bỏ qua, chuyển" and
"Vẫn chuyển" open a confirm screen, and only its "Xác nhận" records the skip or the transfer.

Run / report: `pytest`.

What this does not show: anything about users.

## U2: report at the conclusion, early stop, light yellow

- **Report at the conclusion:** a report reaches staff as soon as a session concludes, whatever button is pressed
  afterwards.
- **Early stop:** "Dừng, tôi muốn chuyển" asks once more, then concludes from what is known. It never concludes
  "looks ordinary" (an ordinary guess becomes "not enough evidence"). Replayed on the E17 Q-unknown sessions:

| Stop at | Group | Looks like a scam | Looks ordinary | Not enough evidence |
|---|---|---|---|---|
| turn 1 | scam (225) | 204 (90.7%) | 0 | 21 |
| turn 1 | ordinary (250) | 14 (5.6%) | 0 | 236 |
| turn 2 | scam | 216 (96.0%) | 0 | 9 |
| turn 2 | ordinary | 5 (2.0%) | 0 | 245 |
| normal end | scam | 219 | 3 | 3 |
| normal end | ordinary | 4 | 238 | 8 |

- **Light yellow:** one customer's "looks like a scam" makes the account light yellow for that customer; others get
  a neutral notice and an opened chat; the yellow banner for everyone needs two different customers. Replayed on the
  three M4 presets, days 71-90, scam % / ordinary % of sessions warned with the graph:

| Preset | Old rule (one customer, yellow for all) | Two customers only | Light yellow (shipped) | Accounts yellow at day 90, old / two customers (ordinary) |
|---|---|---|---|---|
| base | 93.2 / 1.51 | 81.5 / 1.24 | 93.2 / 1.51 | 267 (64) / 120 (0) |
| `s2_high_heterophily` | 93.8 / 1.88 | 83.8 / 1.27 | 93.8 / 1.88 | 264 (65) / 106 (0) |
| `holdout_mixed` | 90.7 / 1.13 | 77.0 / 0.72 | 90.7 / 1.13 | 312 (62) / 162 (1) |

- **No pass rule:** the team chose the light-yellow option on these numbers.

Run / report: the light-yellow table is printed by `python -m e7.onestep_replay` (after the generator, as in M4;
fields `shipped_app_tau`, `two_customers_app_tau.m4`, `two_customers_app_tau.m4_light`, `report_yellow_end`); the
early-stop replay script is not in the archive. Rows: [`results/U2/`](results/U2/).

What this does not show: in the replay no customer comes back to the same account, so the reporter's own warning is
never exercised.

## U3: money-flow rule (rejected) and graph floor counts

**U3a, money-flow rule.** A generator added about 102,000 mock transfers per preset to the synthetic world
(`e7/gen_transfers.py`). The rule: warn when, over 30 days, the receiver got more money from a red account than it
sent to it (money sent to a red account never counts; that is a victim). The threshold was picked on days 56-70;
the product would take the largest pick, 2,000,000 VND. Rule set before any run: scam sessions warned must rise by at
least 5 points on at least 2 of 3 presets, ordinary sessions by at most 1.0 point. The generator was not changed after
the first rule run.

| Preset | Scam sessions warned, days 71-90 | Ordinary sessions warned |
|---|---|---|
| base | +0.67 (152 to 155 of 453) | +0.00 (0 of 2,249) |
| `s2_high_heterophily` | +1.20 (113 to 118 of 420) | +0.00 (0 of 2,288) |
| `holdout_mixed` | +0.42 (150 to 152 of 474) | +0.05 (0 to 1 of 2,218) |

- **Rejected.** Of the scam sessions still unwarned, 24-50% are rings with no red account and 18-28% hijacked
  accounts, which money from a red account cannot reach. Until 3 Dec transfer history entered the product only as displayed facts
  in the account profile. Since M5 transfers are also a feature of the trained scorer and an edge of the staff groups; they never
  promote an account to yellow. `e7/money.py` and `e7/money_replay.py` are not imported by the product.

**U3b, demo world.** The product's 300 accounts (`app/demo_world.json`) with transfers, reports and red labels, built
by `python -m app.build_world` from the v2 base preset at day 70 and its mock transfers; the command rebuilds the
tracked file byte for byte. In the first file every report time was a day count too large (235 of the
409 world reports dated up to 69 days after the load); a hand check of the staff page on 2 Dec found that a staff
clear left 21 of the 24 light-yellow accounts in the list. The file now has the true report and opening times; the
accounts, transfers and examples are the ones first chosen (`app/build_world.py` says how), and a fresh seed gives
the same 22 red, 1 graph-yellow, 11 report-yellow and 24 light-yellow accounts and 124 staff clusters as before. On 3 Dec, with the trained scorer in the app, a fresh seed gave the same 22 red, 1 graph-yellow and 11 report-yellow accounts, and 105 to 107 staff clusters (in one run on 3 Dec: 106 in the engine, 19 with 2 or more accounts on the page and 86 single accounts hidden), not 124: the groups are now built over all four kinds of edge. The Louvain seed is fixed, yet the count was 105, 106 or 107 between runs and the cause is not found.

**Graph floor.** (Measured in U3 with the M4 session rule; not measured again under M5, so these counts say nothing about the trained scorer's warnings.) When the graph warning holds for a session, an ordinary guess ends "not enough evidence" with a
fixed sentence (`core/session.py`, `tests/test_graph_floor.py`). Replayed on days 71-90 with the two-customer rule:

| Preset | Scam sessions with a warning lifted from "ordinary" | Ordinary sessions lowered (of all ordinary) |
|---|---|---|
| base | 17 of 287 | 28 (1.2% of 2,249) |
| `s2_high_heterophily` | 24 of 297 | 29 (1.3% of 2,288) |
| `holdout_mixed` | 9 of 268 | 16 (0.7% of 2,218) |

These lifts are 17 of 26, 24 of 36 and 9 of 21 of **all** scam sessions on days 71-90 that the simulated chat called
"ordinary" (receivers not red), not only of those with a warning. The verdicts are the E7 simulated chat verdicts
(two levels only), not Run C's, so every ordinary session with a warning is lowered.

Run / report: `python -m e7.gen_graph --preset base s2_high_heterophily holdout_mixed`, `python -m e7.gen_transfers`,
`python -m e7.money_replay`; on 1 Dec 2026 the written `data/U3/replay.jsonl` equals
[`results/U3/replay.jsonl`](results/U3/replay.jsonl) byte for byte. The graph-floor replay script is not in the
archive. Rows: [`results/U3/`](results/U3/).

What this does not show: real money flows; the floor's effect on Run C's verdicts.

## U4: try-outs on the live chain

The first five try-outs on the product page (`web/samples/tryouts.json`) were each run 3 times on 2 Dec through the
product with the fine-tuned chat model, the reader and the OCR service. Try-outs 6 and 7 were added on 3 Dec (below).

| Try-out | Expected | Result (3 runs) |
|---|---|---|
| 1. Job offer on Telegram, screenshot sent after one question | looks like a scam | looks like a scam x3, 1 question |
| 2. Cousin on Messenger, urgent | looks like a scam | looks like a scam x3 |
| 3. Coffee shop, a known seller | looks ordinary | looks ordinary x3, 0 questions |
| 4. "Chuyển cho chị Tâm." | not enough evidence | not enough evidence x3, 3 questions (the fine-tuned chain of 2 Dec) |
| 5. Camera from a Facebook group, phone shared with a red account | graph warning; never "looks ordinary" | warning 3/3, looks like a scam x3 |

- Before the graph floor existed, try-out 5 ended "looks ordinary" twice next to the warning; the floor was added
  and the try-out was rerun.
- The try-out stories were checked against every case and training file (897 files): at most 4 shared word
  4-grams.
- On 3 Dec the page was reworked (the customer page as a simulated phone with a confirm screen, a fourth staff page
  for groups of related accounts with the path to a confirmed account). On a fresh seed in a preview, with the chat
  on the fallback model, the five try-outs ended as expected once each (1 and 2 "giống chiêu lừa", 3 "giống giao dịch
  bình thường" with no question, 4 "chưa đủ căn cứ", 5 with the graph warning and "giống chiêu lừa"); the four
  staff pages, both label actions and the restore button were checked by hand. The three runs per try-out on the
  live chain were not repeated on the reworked page.

Run / report: not in the archive.

**Try-outs 6 and 7, and 5 again, on 3 Dec.** Run through the app with the trained scorer and the demo data
seeded, the chat, reader, table and conclusion all on `gemini-3.5-flash-lite` (no GPU box, no OCR service), each 3
times, as `user1`, with the answer text of `web/samples/tryouts.json`. Before each run the reports of the receiver
were deleted. Try-out 6 names the backup account 000123450010 in the story; try-out 7 carries a link.

| Try-out | Warning line in the chat | Conclusion (3 runs) |
|---|---|---|
| 5. Phone shared with a confirmed account | 3 of 3 | looks like a scam x3, 1 question each |
| 6. Backup account that staff confirmed | 3 of 3 | looks like a scam x2; "not enough evidence" x1 (the graph floor, `san_do_thi` set), 1 question each |
| 7. Link shared with a confirmed account | 3 of 3 | looks like a scam x3, 0 questions |

No run ended "looks ordinary". The wording of try-outs 5 to 7 was changed on 3 Dec to plain words; the stories of 5 and 7
are as before, and the story of 6 now says "tài khoản dự phòng" and not "stk".

Try-out 4 was not rerun in the three runs of 3 Dec. In one other check on 3 Dec on the fallback chat chain it ended "giống chiêu lừa" after one answer. The chat prompts and the decision code of `core/` are the same as in the 2 Dec runs; only two fixed sentences shown to the customer in the graph floors changed, and they do not enter the chat. So this is most likely the fallback model's variance, and it is possible on any build: "not enough evidence" for try-out 4 holds for the runs listed above, not for every chain.

What this does not show: three runs of seven stories are a smoke test; the runs of 3 Dec used a different chat model from
the runs of 2 Dec.

## D1: rented GPU speed test

The fine-tuned model (Run C epoch 2) on a rented RTX A5000 24 GB (0.27 USD/h, Montreal), 18.4 min, 0.083 USD.

- **Same answers:** same decision and scenario on 100 of 100 first turns as on the team's GPU server; on 100 full
  sessions, right scenario 87 of 100 on each machine.
- **Speed:** full sessions p50 1.22 s per turn (GPU server 1.15 s); the network from Vietnam adds about 0.6-0.7 s.
- **A replacement pod** serves in about 4 minutes, so the automatic fallback must cover at least that long.
- vLLM at memory share 0.88 takes 20.7 of 24.6 GB; the share must come down to leave room for OCR.

Run / report: not in the archive.

What this does not show: behaviour over days.

## D2: deployment rehearsal

The whole deployment (app image, compose file, HTTPS proxy, watcher, GPU-box script with a reverse tunnel) was
rehearsed end to end with the fine-tuned model and the OCR service on one GPU (RTX 4060 Ti 16 GB).

- 20 sessions, 0 HTTP errors; every chat call answered by the local model while the GPU box was up.
- **Failures injected, each ending in a finished session:** no GPU box (answered by `gemini-3.5-flash-lite`);
  vLLM killed (next turn on the fallback in 3.1 s, local model back after about 70 s); OCR killed (turn finished
  without the cross-check); tunnel stopped 3 min (fallback, reconnected in 6 s); GPU box frozen (8 s timeout, then
  the fallback).
- **Eight problems were found and fixed by rehearsing**, the worst a keep-alive race that sent 9 of 35 local calls
  to the fallback (0 of 35 after the fix).
- **Rerun on the release build:** 11 sessions, 0 HTTP errors, 0 fallbacks; one OCR call timed out on the first
  screenshot after start. Since then the GPU start script sends one chat call and one OCR call before it reports
  ready; in the S1 smoke the first screenshot's cross-check answered in 2.63 s. The warm-up image is the same file
  try-out 1 sends, so this does not show a cold OCR service on a different image.
- **Trial deploy on a rented pod:** its `/workspace`, which holds the GPU box's state and the checkout, is a network
  mount where `chmod` has no effect (every file stays mode 666), so ssh refused the tunnel key kept there. Since then
  the GPU start script runs ssh from a mode-600 copy of the key in the pod's own memory (`/dev/shm`). Measured on the
  next trial run: with the key only on that mount (mode 666), the copy had mode 600 in a mode-700 directory, the
  tunnel came up, both warm-ups passed and the app box's health check showed the local model not skipped and OCR on
  and answering. Measured disk on that pod's volume disk (a network mount): about 35 GB after the install, about 44
  GB estimated with uv's cache (the venvs about 1.8 times their size on the rehearsal server's disk); a 50 GB volume
  disk ran into its quota. After the volume disk was grown to 80 GB the container restarted and the state directory
  was kept (34 GB in use, no reinstall, uv's cache not recreated). Measured times, not one clean cold run: installs
  2 min 14 s (vLLM) and 1 min 23 s (OCR), downloads done within 12 minutes of their start; on a later start vLLM was
  ready after 8.5 minutes (from the network mount, plus compile) and OCR 2.5 minutes later. A restart with
  nothing reinstalled took 11 min 39 s from `stop.sh` to `running` (vLLM ready 8 min 55 s after it started: about 6
  minutes of Python imports from the network mount, 17 s weights, 111 s engine start of which 50 s torch.compile;
  OCR 1 min 39 s later), against 54 s on the rehearsal server's ordinary disk; the chat runs on the fallback model
  meanwhile. A run started with `nohup` from an ssh session that then closed went on to `running`. A fresh pod is
  estimated at 25-30 minutes to the first local answer.

Run / report: `deploy/README.md` holds the runbook. The rehearsal scripts are not in the archive.

What this does not show: the D2 rehearsal had no real certificate, fresh VM or rented pod. The trial deploy of 2 Dec
ran the GPU side on a rented pod and the app under a real HTTPS name (its health check over HTTPS answered 200).

## R1: release branch timing and checks

The release build added the fallback chain. With the local chat model down: a refused connection costs about 1 s
before the fallback answers (first turn 1.96 s with the real fallback); a hung connection cost 21.9 s before the
local timeout was set to 8 s (9.0 s after, measured with a fake fallback only).

Run / report: not in the archive.

What this does not show: timings with the real fallback after the timeout change.

## S1: runtime fixes after a pre-submission read

On 1 Dec, the team's AI coding assistant, in fresh sessions that had not seen the project before, read the release
tree as a first-time reader would; the runtime findings were fixed on the same day.

- **What a customer or a model can now meet:** the opening and each message are limited to 2,000 characters (413
  before any model call; the longest customer text in the test sets is 360 characters); uploads to 8 MB and to PNG,
  JPEG or WebP by file signature; account number and amount are checked on every route that takes them; one turn at
  a time per session (a per-session lock); the staff restore button copies the database first and never reuses a
  report id; the app refuses to start with a broken scenario file; the anonymous health check no longer lists the
  model chains; of `e7/` the image holds `__init__.py` and the six modules the app imports (`service.py`, `one_step.py`,
  `graph_engine.py`, `multigraph.py`, `scorer.py`, `worker.py`) and the trained model `artifacts/graph_gbdt.joblib`.
- **The bytes sent to models:** `tests/test_prompt_bytes.py` runs six fixed sessions (opening, answers, screenshot
  reading, history, table fill, conclusion, Jev) on two model chains (deployed: local chat, Gemini reader and writer;
  fallback: Gemini chat, Anthropic reader and writer) and pins each by one sha256 over every request body, against
  values produced on the tree before the change. 10 of the 12 are identical. The 2 that differ contain a `<` in the
  customer's text: since S1 a `<` in the history or in the screenshot JSON is sent to the chat model as `＜`, so
  customer text cannot close a tag of the prompt. No measured conversation contains a `<` (0 of the 775 openings in
  `sim/cases` and `sim/cases_v2`; 0 of the 8,067 messages in the `history` field of the 3,325 sessions in the seven
  session files in `results/`), so every measured prompt is still sent unchanged.
- **Container smoke with the real GPU box:** login cookie `Secure`, customer 403 on staff pages. Try-out 1 ended
  `giong_chieu_lua` (question 3.55 s, screenshot and conclusion 5.72 s, OCR cross-check ran); try-out 5 had the graph
  warning from the first turn and ended `giong_chieu_lua` (screenshot turn 3.87 s, OCR ran); every chat call on the
  local model. Refusals: 2,001 characters 413, 1,996 characters 200, text sent as an image 415, over 8 MB 413,
  account "abc" 400, amount -5 400. A restore during an open session returned in 0.11 s and the session went on and
  saved its report under a new id. A broken scenario file stopped the container (exit code 3). GPU start to running
  about 63 s, warm-up calls 1 s each, GPU memory 11.1 GB; app memory 151 MiB after the smoke. Spend 0.0105 USD.
- **Left as is:** pytest stays in the image (removing it changes the locked requirements); functions only the
  simulator uses stay in `core/` with a comment; after a restore, a session concluded before it shows "báo cáo
  #null" (fixing it needs new customer wording); the customer-facing wording of the new refusals waits for the
  wording pass.

Run / report: `python -m pytest tests/test_prompt_bytes.py tests/test_runtime_limits.py`; the smoke scripts are not
in the archive.

What this does not show: the smoke ran on the tree before the last two review fixes (the account check on the staff
label route and a price-table row; both covered by the suite run after them), and its warm-up image is the same file
try-out 1 sends. Resistance to instructions hidden in a message or a screenshot is still not measured. The
table-fill prompts still receive the customer's text as typed; a fill is kept only when its quote is literally in
the customer's message (`core/dialog.py::quote_in`).

## S2: conclusion wording

On 2 Dec the five try-outs, run by hand on the deployed tree (local chat model, writer `gemini-3.5-flash-lite`), ended
with the expected verdicts, but the last chat message read like a filled-in form: a field label and a raw value
joined by a colon ("liên lạc qua kênh nào: telegram"), the customer's whole opening message quoted back, a list of
quoted scraps, a point of almost no weight ("tài khoản cá nhân", log-likelihood ratio 0.031), the screenshot note
left hanging at the end, a greeting in the last message of a chat, and a check rewritten from "người hoặc tổ chức" to
"tổ chức". No earlier record in this file measured the wording of this message (T1b counted how often the evidence
behind it quotes a wrongly filled field, which is a table-fill question).

- **First wording** (`core/dialog.py`: the conclusion writer's input and prompt only): each point the customer met
  was passed as a ready clause addressed to "bạn" instead of a field label and an id; what only the other side can
  claim (who they are, a "safe" account, an error to fix) was worded as what they say; the strongest point is always
  kept, the others only from a log-likelihood ratio of 0.5, at most three, and of two points that say the same thing
  only one; the customer's own words go with a point only when they are 8 words or fewer; a point seen only in a
  screenshot is marked so that the message says so in that sentence; what is still unknown ("chưa đủ căn cứ") is
  passed as plain questions; an ordinary verdict's message names at most its first check (the page lists every check
  under the message). That prompt asked for 2-4 natural sentences, no greeting, the verdict in the first sentence,
  the customer's words only inside quotation marks, no word that vouches for the transaction or the other side
  unless the input has it, and checks copied without changing whom they are about. On the 45 inputs below the form
  went away (old → new: field label 1 → 0, raw id 5 → 0, greeting 4 → 0, quote over 8 words 18 → 0, verdict missing
  from the first sentence 2 → 0; over 90 words 1 → 1). Then one clause was removed from the ordinary style
  instruction, because one of the 13 ordinary texts had copied it into the message ("Bạn có thể xin giấy biên nhận
  cọc có chữ ký và không cần làm phiền thêm."); worded again, none of the 13 had it (the old prompt, whose ordinary
  instruction ends with the same clause, put it into all 13).
- **Tone pass:** the project's owner then read the texts and asked for a natural, respectful voice that is not
  stiff, so that a customer chats at ease and trusts a scam warning. The prompt now says who reads the message
  (someone about to transfer, maybe in a hurry or under pressure) and how to talk to them (a careful acquaintance:
  calm, everyday words, short sentences, what the assistant sees and why, the decision left to them; no lecturing, no
  blaming them for telling too little, no exclamation mark), names report-style phrases to avoid ("bạn đã gặp việc",
  "điểm trùng", "tình trạng", "cùng với việc"), and gives each verdict a shape, e.g. "Câu chuyện của bạn giống chiêu
  lừa <name>. Mình thấy giống vì <their points>. Trước khi chuyển, bạn nên <one check>." The assistant calls itself
  "mình", as the fixed texts already do. The customer's words are no longer quoted: they are a hint for saying a
  point more specifically, retold with the pronouns turned ("Em họ mình" becomes "em họ bạn"), because fragments
  such as "Nó giục chuyển trong 15 phút." did not fit a sentence as quotations and carried the customer's pronouns
  into the assistant's sentence. A claim of the other side reads "người kia nói họ là ..."; "chưa đủ căn cứ" names at
  most two unknowns (three made one sentence too long to read). Tried on the same inputs and dropped: a fixed
  outline with its own connecting words (copied literally into every message), keeping quotations, and an opener
  "Bạn đừng ..." for checks that forbid something (it turned "Dừng nạp thêm" into "Bạn đừng dừng nạp thêm", the
  opposite advice, in 3 of 9 draws).
- **Untouched:** the verdict (fixed before this call), the scenario name, the checks shown under the message, the
  rule that the message says only what is in its input, the 90-word limit, the fixed fallback text, the floors' fixed
  sentences (no wording call), the story table and the staff report. After each change the 12 fixed runs of
  `tests/test_prompt_bytes.py`, compared body by body with the tree before, gave a byte-identical body for every
  request but the conclusion writer's, and for the Jev body; the test pins the writer's body apart from the rest.
- **Before/after:** 45 conclusion inputs, built once through the product's own path, worded by the old and the new
  prompt with the same model (`gemini-3.5-flash-lite`) and call settings: the five try-outs three times each (chat
  on `gemini-3.5-flash-lite`, as no GPU was up; the screenshot sent as the page sends it) and 30 finished sessions
  of E17 on test set v2 (local chat model), drawn with seed 20261202: 15 on scam cases, 10 on ordinary cases, and the
  5 sessions that end "chưa đủ căn cứ" (all there are). The table is the last run, the old prompt against the shipped
  one (the old prompt's own counts move between runs, e.g. quotes over 8 words between 18 and 22 in five runs).

| In the message (45 inputs) | Old prompt | New prompt |
|---|---|---|
| Field label followed by a colon | 1 | 0 |
| Raw id | 3 | 1 (a lower-cased "telegram", not an id) |
| Greeting | 0 | 0 |
| Quote longer than 8 words | 19 | 0 |
| Quotation other than the scenario name | 22 | 0 |
| Over 90 words | 1 | 0 |
| Verdict missing from the first sentence | 5 | 0 |
| Vouching word not in the input | 0 | 0 |
| Doubled word ("cọc cọc") | 0 | 0 |
| Lower-cased Zalo, Facebook, Messenger, Telegram or VNeID | 3 | 1 |
| "đừng dừng" (a check turned round) | 0 | 0 |

- **Read by hand:** the 45 new texts of that run, and 135 more (three draws per input) by a second reader: no claim
  outside the input, no check turned round, no greeting. Left as is: a check that forbids something reads stiffly
  ("bạn nên không tự chuyển lại và báo ngân hàng ..."); the customer's hurry given as a second reason for an ordinary
  verdict ("bạn cũng đang vội ...", in this run and 2 of the 3 extra draws: the story table attaches "Đang vội,
  chuyển cho xong thôi." to "no pressure"); a scenario name that is a list stays a list ("đặt cọc combo du lịch, vé
  máy bay, hàng giá rẻ trên trang giả" for a camera, a card reader or lemon seedlings); one text keeps the other
  side's "nó" from the customer's words ("đóng viện phí cho bạn nó"), one has the other side say what the customer
  wrote ("người kia xưng là bác sĩ, bảo vợ bạn được truyền máu ở bệnh viện"), one says "trước khi chuyển" twice; in
  the extra draws, 1 of 135 runs the clause and the customer's words together ("tiền đặt cọc cọc trước 1 triệu để
  giữ hàng") and 1 of 3 on one input drops "người kia xưng là" ("anh bên thuế gọi điện cho bạn").
- **The bare request to transfer:** on the deployed tree, try-out 3 ended "giống một giao dịch bình thường vì người
  kia yêu cầu bạn chuyển tiền": its only point, which is true of everyone on the page. Under an ordinary verdict that
  point (the value `chuyen_tien` alone) now goes to the writer only with the customer's words, and the points behind
  it still need a log-likelihood ratio of 0.5; with none left the writer names the kind of transaction. On that
  try-out's table, the same with a weak second point, and a bill payment with only that point (4 draws each), the
  old input gave that reason in 12 of 12 and the new one the kind of transaction in 12 of 12, with nothing from
  outside the input; each of the 45 inputs above gives the writer the same input as before. A scam verdict keeps the
  point: given no point (`gia_cong_an__5`, its only point), the writer filled the reason with general words in 4 of
  4 ("Mình thấy những điểm này khá quen thuộc."), so a scam message can still give that reason.

Run / report: the input builder, the comparison script and the 45 pairs are not in the archive.

What this does not show: one wording per prompt and input in the counted run, from a model that is not
deterministic (the old prompt's counts moved by up to 5 between runs); with the first wording, a later run opened
one text's advice with "Để an toàn," (the counter's word list has "an toàn") and 0 of 8 more sends of the same request
did; the counts are pattern matches (field labels, ids, word lists) plus reading; the voice was judged by two
readers, not by customers; the try-outs' conversations ran on the fallback chat model; no customer has read the
messages.

## Limits that apply to the whole record

- No real users anywhere. Simulated users are more cooperative than real ones and are told the scenario description.
- Test and training data come from one generator family; there is no out-of-distribution test.
- The 56 real screenshots are a development set from E14 on.
- The graph numbers come from a synthetic world written by the same team as the rule.
- Most configurations were run once.
