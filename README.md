# Pretransfer Scam Assistant

Entry for MoMo Tech Contest 2026, topics "Anti-fraud" and "AI assistant".

## What the product does

- It steps in on a wallet's transfer screen, before the customer sends money to an account that is new to them,
  reported, or confirmed as a scam.
- It asks what the transfer is for, in a short chat (at most 3 questions), and can read a screenshot of the
  conversation that led to it.
- It says which of 25 known situations the story resembles (15 scams, 10 ordinary transfers), the usual signs of
  that kind of situation (only when it looks like a scam), and the things to check. It never blocks: the customer
  decides.
- Every conclusion becomes a structured report for fraud staff. Staff confirm or clear the account; a confirmed
  account warns the next sender. A later session whose story or screenshot contains a phone number, link or backup
  account linked to a confirmed account, with a trained score at or over its stored threshold, gets a warning.
- For whom: the wallet's customers at the moment of payment, and the fraud staff who review what they report.

## How to try it

The link and the logins (`user1`-`user3` for customers, `admin` for staff) are in the submitted PDF. The transfer
page is a simulated phone. "Gợi ý dùng thử" (a column beside the phone on a wide screen, a sheet opened from the
header on a phone) lists seven try-outs, each with the account to type and what to expect; the tab "Chi tiết kỹ
thuật" beside it shows what the system did at each step:

1. Việc làm cộng tác viên online: a job offer on Telegram; send the sample screenshot when asked. Expect "giống chiêu
   lừa".
2. Người quen nhắn mượn tiền gấp: a cousin asks on Messenger for urgent money. Expect "giống chiêu lừa".
3. Trả tiền cho quán quen: a coffee shop the customer knows. Expect "giống giao dịch bình thường".
4. Kể quá ít để kết luận: "Chuyển cho chị Tâm." and little else. Expect "chưa đủ căn cứ" on the fine-tuned chat
   model, as in all three runs of 2 Dec. On the fallback chat chain it ended "giống chiêu lừa" after one answer in one
   check on 3 Dec, so this expectation does not hold on every chain.
5. Số điện thoại người bán trùng với một tài khoản lừa đảo đã xác nhận: a camera bought from a Facebook group; the
   phone number in the story also appears in reports about a staff-confirmed scam account. Expect a warning line in
   the chat, and never "giống giao dịch bình thường".
6. Người bán dặn chuyển sang một tài khoản phụ đã bị xác nhận lừa đảo: the story names a backup account that staff
   confirmed. Same expectation as 5.
7. Đường link trong lời kể trùng với đường dây lừa đảo đã biết: the link in the story also appears in reports about
   a confirmed account. Same expectation as 5.

Then log in as `admin`: the report is on the staff page "Báo cáo", the account waits on "Phê duyệt" to be confirmed
or cleared, and the warning changes for the next sender. Try-outs 1 to 5 were run three times each through the live
chain on 2 Dec, and try-outs 5 to 7 three times each on 3 Dec on a different chain ([U4](EXPERIMENTS.md#u4-try-outs-on-the-live-chain)).

## What is real and what is simulated

| Real | Simulated |
|---|---|
| The chat, the screenshot reader, the OCR cross-check, the conclusion and its wording: real model calls | Money movement: no money moves |
| The fine-tuned chat model on a rented GPU, with paid models as fallback | The account world: 300 made-up accounts with transfers, reports and labels (`app/demo_world.json`) |
| Reports, staff decisions, label changes and the account graph, stored in SQLite | The wallet itself: the pages imitate a transfer flow and are not MoMo's app |
| Test cases and experiment numbers in this repository | Every user in every experiment: an LLM plays the customer |

No wallet customer data is used. The only real-world material is the public scam screenshots and case reports listed
under Declarations. Account numbers, phones and names in the product and the test sets are made up.

## How a check runs

```mermaid
flowchart TD
    A[Customer enters account and amount] --> B{Account label}
    B -- familiar --> Z[Transfer as usual]
    B -- new --> C[Offer a short check]
    B -- reported or confirmed --> W[Warning card]
    C -- accepted --> D[The check]
    W --> D
    C -- skipped --> K[Skip, recorded for staff]
    W -- skipped; a confirmed account asks once more --> K
    D --> S[Optional screenshot]
    S --> R["Reader: gemini-3.5-flash-lite, then claude-haiku-5-5"]
    R --> O["OCR cross-check of account and phone numbers: PP-OCRv6 (skipped when down)"]
    O --> E
    D --> E["Chat turn: fine-tuned Qwen3-4B on the GPU box, then gemini-3.5-flash-lite, then claude-haiku-5-5"]
    E --> F{Enough to conclude?}
    F -- no, at most 3 questions --> E
    F -- yes --> G["Conclusion, worded by gemini-3.5-flash-lite, then claude-haiku-5-5"]
    G --> H{Customer decides}
    G --> P[Report to staff]
    P --> Q[Staff confirm or clear; account graph updates]
```

- **The graph:** a phone number, link or backup account in the customer's story or screenshot that is linked to a
  staff-confirmed account, and a trained score at or above its stored threshold, warns that session. Staff alone make
  an account red; the graph raises at most to yellow, and money flow never does. With that warning, a graph-yellow or confirmed receiver, or an early
  stop, the conclusion is never "looks ordinary".
- **Look-alike floor:** an ordinary guess of buying from a new online seller, which the scenario file says cannot be
  told apart from a deposit scam by the story alone, ends "chưa đủ căn cứ" with a fixed sentence and two checks.
- **Light yellow:** after one customer's scam conclusion about an account, that customer sees their own reminder
  next time; every other customer gets a neutral notice with the check opened. The yellow banner for everyone needs
  two different customers. Red comes only from staff.
- **Failures:** a chat turn that fails on every model concludes "chưa đủ căn cứ", so a session always ends.
- **Jev score (optional, off by default):** orders the staff queue inside each verdict group. It never changes what
  the customer sees.

## Headline numbers

Rows 1-3: simulated users on 475 test cases (225 scam, 250 ordinary), one run each; real users would do worse (see
[How to read the numbers](EXPERIMENTS.md#how-to-read-the-numbers)). Rows 4-5: replays on a synthetic account world (the one-step rule of M4, and the trained scorer of M5).
Rows 6-7: real and synthetic screenshots, one or two runs.

| What | Number | Section |
|---|---|---|
| Fine-tuned chat model, with the account line the product sends: right scenario | 87.8% (417 of 475) | [E17](EXPERIMENTS.md#e17-chat-models-with-the-account-line-the-product-sends) |
| Same: scams called ordinary | 3 of 225 (`gemini-3.5-flash-lite`: 15 of 225) | [E17](EXPERIMENTS.md#e17-chat-models-with-the-account-line-the-product-sends) |
| Same: ordinary transfers called a scam | 4 of 250 | [E17](EXPERIMENTS.md#e17-chat-models-with-the-account-line-the-product-sends) |
| Account graph, synthetic world (preset `base`, days 71-90): sessions warned, scam / ordinary, without the graph and with it. A session counts as warned when its account is red or yellow at entry, or when the clues of this session reach the threshold. The world and this replay regenerate from the tree ([`e7/README.md`](e7/README.md)) | 65.3% / 0.27% without; 93.2% / 1.51% with the one-step rule of M4 (the app ran it until 3 Dec) | [M4](EXPERIMENTS.md#m4-account-graph-in-the-product) |
| Account graph, since 3 Dec: the trained scorer's session warning on the same kind of sessions, with a stand-in for "already yellow at entry" (a different count from the row above, so compare only inside the M5 table): label or one-step rule against label or shipped rule | base 92.49% / 1.65% against 91.61% / 0.85%; `s2_high_heterophily` 92.20% / 2.10% against 92.43% / 0.79%; `holdout_mixed` 90.29% / 0.80% against 90.07% / 0.49% | [M5](EXPERIMENTS.md#m5-trained-graph-scorer-in-the-product-3-dec-2026) |
| Screenshot reader on 56 real screenshots: strings found | 88.0% (103 of 117) | [E15](EXPERIMENTS.md#e15-the-products-screenshot-reader-on-real-screenshots) |
| OCR cross-check, 56 real screenshots, two reader runs: wrong numbers caught (flagged or repaired) with the shipped rules, chosen after the data; with the rules set before. Right numbers wrongly flagged or repaired, all sets | 7 of 11 and 3 of 8; 5 of 11 and 2 of 8. 0 of 302 | [E14](EXPERIMENTS.md#e14-ocr-cross-check-of-numbers-read-from-a-screenshot) |

## Repository map

Reading order for a first look: this file, then [`EXPERIMENTS.md`](EXPERIMENTS.md) (index table first), then
`core/session.py` and `app/main.py`.

| Path | What it is |
|---|---|
| `app/` | FastAPI app: routes, SQLite store, logins, demo world. Not used by the experiments |
| `core/` | The product's logic: session, chat prompt, reader, OCR check, account lookup, model chain |
| `web/` | The transfer page, the four staff pages (Tổng quan, Báo cáo, Phê duyệt, Nhóm liên quan), the try-outs, fonts |
| `scenarios/` | The 25 scenarios: the 15 scams written from published police and news warnings, the 10 ordinary ones written by the team ([`scenarios/README.md`](scenarios/README.md)) |
| `e7/` | The account graph (`multigraph.py`, `scorer.py`, `worker.py`, `service.py`, `one_step.py`, the artifact `artifacts/graph_gbdt.joblib`), the synthetic world generator (`gen_graph.py`), the training script and the replays; [`e7/README.md`](e7/README.md) lists what the app imports and the commands that regenerate the numbers |
| `sim/` | Simulated users, test set v2 (`sim/cases_v2/`), chat experiment runners ([`sim/README.md`](sim/README.md)) |
| `e1/`, `e6/`, `teacher/` | Image experiments and the fine-tune; classifier experiments and reports; teacher dialogues |
| `deploy/` | Deployment: compose file, HTTPS proxy, watcher, GPU-box scripts ([`deploy/README.md`](deploy/README.md)) |
| `tests/` | Unit and API tests, no model calls |
| `results/` | Rows behind the headline numbers, with the command that prints each ([`results/README.md`](results/README.md)) |
| `docs/` | Rules declared before each experiment, design decisions, sources of the real-world data, the first graph design |

What the team considers its strongest parts:

- Most keep-or-drop rules were written before the run, and the record says where one was changed after a result.
- A 4B open model fine-tuned on a teacher's dialogues misses fewer scams than the paid model it replaces
  ([E13](EXPERIMENTS.md#e13-lora-fine-tune-of-qwen3-4b-as-the-chat-model-runs-a-b-c),
  [E17](EXPERIMENTS.md#e17-chat-models-with-the-account-line-the-product-sends)).
- The verdict is fixed by code, not by the model's wording; the floors are tested without a model
  (`core/session.py::_conclude`, `tests/test_graph_floor.py`, `tests/test_look_alike_floor.py`).
- Every model call has a fallback and a session always ends: unit tests cover a local model that is down, hangs or
  is skipped, and every model down (`tests/test_fallback.py`); the rehearsal injected a missing GPU box, a killed
  vLLM, a killed OCR service, a cut tunnel and a frozen box ([D2](EXPERIMENTS.md#d2-deployment-rehearsal)).
- Every route except the health check is tested to need a login, every staff route to refuse a customer, and a
  forged cookie to fail (`tests/test_api.py`). Without a login the health check reports only whether the local
  model and the OCR service answer.
- The bytes sent to the models are pinned: every request body of six fixed sessions on two model chains is checked
  by sha256 (`tests/test_prompt_bytes.py`). 10 of the 12 equal the tree before the last runtime fixes; the 2 with a
  `<` in the customer's text differ on purpose ([S1](EXPERIMENTS.md#s1-runtime-fixes-after-a-pre-submission-read)).
- Input is bounded before any model call: text up to 2,000 characters, uploads up to 8 MB and only PNG, JPEG or
  WebP, account number and amount checked, one turn at a time per session (`tests/test_runtime_limits.py`).
- The product's session warning and its replay call the same function (`e7/service.py::session_warning_holds`), and
  the persistent yellow's one-step path is `e7/one_step.py`, the file the M4 replay measured; the simulator runs the
  product's chat prompt from `core/`.
- The account-graph numbers regenerate from the tree: the synthetic world is rebuilt in seconds, and two result
  files (`results/U2/replay.jsonl`, `results/U3/replay.jsonl`) come out byte for byte; the commands are in
  [`e7/README.md`](e7/README.md).
- A table field is filled only with a quote copied from the customer's message (`core/dialog.py::quote_in`).
- The GPU box opens no public port: it dials the app box through a restricted SSH tunnel (`deploy/tunnel/`).

## How to run

Local: copy `.env.example` to `.env` and set `GEMINI_API_KEY`, `DEMO_PASSWORD` and `SESSION_SECRET` (with an empty
secret no login is valid). The logins `user1`, `user2`, `user3` (customers) and `admin` (staff) then work with
`DEMO_PASSWORD`. The tests need none of these values.

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.lock
./run_app.sh                         # http://localhost:8000/ ; staff pages from /web/staff.html
.venv/bin/python -m pytest -q        # tests, no model calls
```

Without the GPU box the chat runs on `gemini-3.5-flash-lite` and the reader skips the OCR cross-check.

Docker compose (app, HTTPS proxy, watcher, tunnel end): `docker compose up -d` after filling `.env` builds the
images from this checkout; the live app box instead pulls prebuilt images by digest (`deploy/README.md`, "App box
from prebuilt images"). The GPU box (fine-tuned chat model on vLLM and the OCR service) dials the app box through an
SSH tunnel. The full runbook is [`deploy/README.md`](deploy/README.md).

Experiments need extra packages (`requirements-eval.txt`, `requirements-ocr.txt`; `requirements-experiments.txt` for
the vLLM runs and `requirements-train.txt` for the fine-tune, which pin only the versions those runs recorded) and
data that is not in the repository; each section of `EXPERIMENTS.md` gives its command.

**The fine-tuned adapter.** The submission archive holds the LoRA adapter the product's chat model runs, in
`weights/qwen3-4b-e13c/`: `adapter_model.safetensors` (66,127,776 bytes, sha256
`b2bf08cdeb74c48b576791c0b86e2c36731788dbff29ab0010f00fcfe12d161d`) and `adapter_config.json` (rank 16 on
`Qwen/Qwen3-4B-Instruct-2507`; E13, Run C, epoch 2). The folder is not in the git repository (`weights/` is
git-ignored). The live GPU box does not read this copy: it downloads the same file from a private model repository
with an access token that is not part of the archive, and `deploy/gpu/start.sh` stops on any other sha256
(`ADAPTER_SHA256`). To serve it yourself, put the two files in a model repository you control and set
`ADAPTER_REPO`, `ADAPTER_SHA256` and `HF_TOKEN` as in [`deploy/README.md`](deploy/README.md).

## Technologies

- **App:** Python 3.12, FastAPI, Starlette, Uvicorn, Pydantic, SQLite, plain HTML and JavaScript.
- **Models:** LangChain chat models over the Gemini, Anthropic and OpenAI-compatible APIs; vLLM 0.34 serving
  `Qwen/Qwen3-4B-Instruct-2507` with a LoRA adapter trained with PEFT; PP-OCRv6 (PaddleOCR) for the cross-check;
  Jev (TypeSafe) for the optional queue score.
- **Graph:** NetworkX, NumPy, SciPy, scikit-learn (`HistGradientBoostingClassifier` and joblib for the trained scorer).
- **Deployment:** Docker Compose, Caddy, an SSH reverse tunnel, a watcher with healthchecks.io pings. The live app
  box runs two images that a GitHub Actions workflow builds from the submission tag and that are pulled from
  Docker Hub by digest; building on the box from this archive uses the same two Dockerfiles
  ([`deploy/README.md`](deploy/README.md)).
- Licences: [`NOTICE.md`](NOTICE.md).

## Declarations

| Item | Content |
|---|---|
| Pre-existing assets | Of the team's own: none (no code, data or weights from before the contest). Work began on 20 Nov 2026 (the first design note and the E1 brief); the first commit is dated 22 Nov 2026. Third-party assets are the rows below and [`NOTICE.md`](NOTICE.md) |
| Fonts | MoMo Trust Sans and MoMo Trust Display, SIL Open Font License (`web/fonts/`) |
| Open models | `Qwen/Qwen3-4B-Instruct-2507` (Apache-2.0), fine-tuned by the team; PP-OCRv6. Tried in experiments only: Qwen3-VL 2B and 4B, Qwen3.5 4B, Qwen3 8B and 14B, Gemma 4 E4B, GLM-OCR, MinerU 2.5 Pro, PaddleOCR-VL 1.6, PhoBERT-base-v2, multilingual-e5 |
| Closed models and APIs | In the product: `gemini-3.5-flash-lite`, `claude-haiku-5-5`, Jev (optional). In experiments: other Gemini, OpenAI and Claude models as references and to write synthetic stories and test cases; a Claude model as the teacher for the fine-tune; `gemini-nano-banana-2.1` for synthetic screenshots |
| AI tools in development | AI coding agents were used to help write the code, tests and documents. AI models (Gemini, GPT and Claude models, named in the row above) were used to generate synthetic data from prompts |
| Data | Synthetic, written by the team's scripts and by the models above. Real-world: 56 scam screenshots and 89 case reports published as warnings by police, government and news sites, each with its source page ([`docs/data-sources.md`](docs/data-sources.md)); used only for scoring, not included in this archive |
| Hardware | Experiments and the fine-tune: a GPU server lent by a member's employer (RTX 4060 Ti 16 GB); rented GPUs for one LoRA run and a speed test. The product: a small cloud VM for the app and a rented GPU for the chat model and the OCR service ([`deploy/README.md`](deploy/README.md)) |

## Known limits

- No real users. Every chat number comes from an LLM playing the customer, which is told the scenario's description.
- Test cases and training stories come from the same generator; 231 of the 475 test cases share a story table with
  a training story. There is no out-of-distribution test.
- The 56 real screenshots were read error by error during development, so they are no longer a clean test.
- The graph is measured on a synthetic world written by the same team as the rule. The trained scorer (M5) has more
  limits: the backup accounts in its training and test sets are made up from the generator's ring and scam labels; the
  negatives use hand-set cuts, so the score steps near them; the replay covers three presets; the persistent yellow
  and the backup-account path are not replayed; one feature (`ppr_co_collector`) has no effect on the score.
- A customer coached by the scammer was never simulated (E8).
- Most configurations were run once.
- Resistance to instructions hidden in a message or a screenshot was not measured.
- Reports are trusted per login: two logins can turn an honest account yellow by typing a confirmed account's phone
  number into checks about it, and one login can lower a scam-linked account's graph score by saving reports that
  carry widely shared numbers. A yellow never becomes red without staff (M4).
- The look-alike floor (added after E17 was read) ends 24 of the 25 honest test cases of buying from a new online
  seller "not enough evidence", and the same shop is offered a check again at the next purchase (E17).

## Glossary

| Term | Meaning |
|---|---|
| Scenario (`kich_ban`) | One of the 25 situations in `scenarios/`: 15 scam, 10 ordinary |
| Look-alike | An ordinary scenario that resembles a scam: six name that scam in `doi_chieu_voi`; `bt_mua_online_nguoi_ban_moi` names `dat_coc_gia_re` in `kho_phan_biet_voi`, because from the story alone the two cannot be told apart |
| `giong_chieu_lua`, `giong_binh_thuong`, `chua_du_can_cu` | The three conclusions: looks like a scam, looks ordinary, not enough evidence |
| Account label (`nhan`) | `moi` new, `dang_bi_bao_cao` reported (yellow), `da_xac_nhan` confirmed by staff (red), `quen` familiar |
| Light yellow (`vàng nhạt`) | An account one customer concluded was a scam: that customer sees their own reminder, others a neutral notice with the check opened; no yellow banner until a second customer reports |
| Story table (`bang_that`) | The case's true facts; the product fills its own copy from the chat for the staff report |
| Account line | The line the chat model gets about the receiving account: label, type, name match |
| Test set v2 | `sim/cases_v2/`, 475 cases, from T6 on |
| The 430 | Test set v2 without the 45 cases rewritten in T6 Part A2 |
| Teacher | The large model whose dialogues trained the student (T5) |
| Run A, B, C | The three fine-tune runs of E13; Run C epoch 2 is in the product |
| Q-known, Q-unknown, F-unknown | The E17 arms: fine-tuned model with the name match known or unknown; `gemini-3.5-flash-lite` with it unknown |
| M1, M2, M3 | Rules for the open screenshot reader (E4), open chat model (E5) and CPU classifier (E6) |
| M4, M5 | The account graph: the one-step rule (M4), the trained scorer in the product since 3 Dec (M5) |
| E1b, T1b, T4b | Follow-ups of E1, T1 and T4, in the same section |
| U3a, U3b | The money-flow rule (rejected) and the demo world, in U3 |
| Part A2, B2, C, D | Parts of T6: rewrite of 45 cases, simulated-user fix, baseline, image-model trial |
| Session warning | The graph warning for one session; the warning writes no label and no report (a check may first load the graph again) |
| Graph floor | With a session warning or a graph-yellow receiver, an ordinary guess ends "chưa đủ căn cứ" |
| Look-alike floor | An ordinary guess of a scenario with `kho_phan_biet_voi` (only `bt_mua_online_nguoi_ban_moi`) ends "chưa đủ căn cứ" with a fixed sentence and the scenario's own checks |
| Jev | TypeSafe's typed-decision API; in the product only an optional staff-queue score |
| GPU box | The rented machine that serves the fine-tuned model and the OCR service |
