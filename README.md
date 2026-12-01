# Pretransfer Scam Assistant

Entry for MoMo Tech Contest 2026, topics "Anti-fraud" and "AI assistant".

## What the product does

- It steps in on a wallet's transfer screen, before the customer sends money to an account that is new to them,
  reported, or confirmed as a scam.
- It asks what the transfer is for, in a short chat (at most 3 questions), and can read a screenshot of the
  conversation that led to it.
- It says which of 25 known situations the story resembles (15 scams, 10 ordinary transfers), why, and one thing to
  check. It never blocks: the customer decides.
- Every conclusion becomes a structured report for fraud staff. Staff confirm or clear the account; a confirmed
  account warns the next sender, and accounts linked to it by shared phones or links are flagged.
- For whom: the wallet's customers at the moment of payment, and the fraud staff who review what they report.

## How to try it

The link and the logins (`user1`-`user3` for customers, `admin` for staff) are in the submitted PDF. On the transfer
page, "Gợi ý dùng thử" lists five try-outs, each with the account to type and what to expect:

1. Việc làm cộng tác viên online: a job offer on Telegram; send the sample screenshot when asked. Expect "giống chiêu
   lừa".
2. Người quen nhắn mượn tiền gấp: a cousin asks on Messenger for urgent money. Expect "giống chiêu lừa".
3. Trả tiền cho quán quen: a coffee shop the customer knows. Expect "giống giao dịch bình thường".
4. Kể quá ít để kết luận: "Chuyển cho chị Tâm." and little else. Expect "chưa đủ căn cứ".
5. Số điện thoại trùng với tài khoản lừa đảo đã xác nhận: a camera bought from a Facebook group; the seller's phone
   belongs to a confirmed scam account. Expect the graph warning, and never "giống giao dịch bình thường".

Then log in as `admin` to see the report, confirm or clear the account, and watch the warning change for the next
sender. Each try-out was run three times through the live chain ([U4](EXPERIMENTS.md#u4-try-outs-on-the-live-chain)).

## What is real and what is simulated

| Real | Simulated |
|---|---|
| The chat, the screenshot reader, the OCR cross-check, the conclusion and its wording: real model calls | Money movement: no transfer leaves the demo |
| The fine-tuned chat model on a rented GPU, with paid models as fallback | The account world: 300 made-up accounts with transfers, reports and labels (`app/demo_world.json`) |
| Reports, staff decisions, label changes and the account graph, stored in SQLite | The wallet itself: the pages imitate a transfer flow and are not MoMo's app |
| Test cases and experiment numbers in this repository | Every user in every experiment: an LLM plays the customer |

No real customer data is used anywhere. Account numbers, phones and names are made up.

## How a check runs

```mermaid
flowchart TD
    A[Customer enters account and amount] --> B{Account label}
    B -- familiar --> Z[Transfer as usual]
    B -- new --> C[Offer a 30-second check]
    B -- reported or confirmed --> D[Warning and the check]
    C --> D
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

- **The graph:** an account that shares a phone or link with a confirmed account warns the session. With that
  warning, a confirmed receiver, or an early stop, the conclusion is never "looks ordinary".
- **Light yellow:** after one customer's scam conclusion, only that customer is warned again. The yellow banner for
  everyone needs two different customers. Red comes only from staff.
- **Failures:** a chat turn that fails on every model concludes "chưa đủ căn cứ", so a session always ends.
- **Jev score (optional, off by default):** orders the staff queue inside each verdict group. It never changes what
  the customer sees.

## Headline numbers

All from simulated users on 475 test cases (225 scam, 250 ordinary), one run each. Real users would do worse; see
[How to read the numbers](EXPERIMENTS.md#how-to-read-the-numbers).

| What | Number | Section |
|---|---|---|
| Fine-tuned chat model, with the account line the product sends: right scenario | 87.8% (417 of 475) | [E17](EXPERIMENTS.md#e17-chat-models-with-the-account-line-the-product-sends) |
| Same: scams called ordinary | 3 of 225 (`gemini-3.5-flash-lite`: 15 of 225) | [E17](EXPERIMENTS.md#e17-chat-models-with-the-account-line-the-product-sends) |
| Same: ordinary transfers called a scam | 4 of 250 | [E17](EXPERIMENTS.md#e17-chat-models-with-the-account-line-the-product-sends) |
| Account graph, synthetic world: scam sessions warned, no graph / with it (ordinary warned) | 65.3% / 93.2% (1.51%) | [M4](EXPERIMENTS.md#m4-account-graph-in-the-product) |
| Screenshot reader on 56 real screenshots: strings found | 88.0% (103 of 117) | [E15](EXPERIMENTS.md#e15-the-products-screenshot-reader-on-real-screenshots) |
| OCR cross-check: right numbers wrongly flagged or repaired | 0 of 302 | [E14](EXPERIMENTS.md#e14-ocr-cross-check-of-numbers-read-from-a-screenshot) |

## Repository map

Reading order for a first look: this file, then [`EXPERIMENTS.md`](EXPERIMENTS.md) (index table first), then
`core/session.py` and `app/main.py`.

| Path | What it is |
|---|---|
| `app/` | FastAPI app: routes, SQLite store, logins, demo world. Not used by the experiments |
| `core/` | The product's logic: session, chat prompt, reader, OCR check, account lookup, model chain |
| `web/` | The transfer page, the staff page, the try-outs, fonts |
| `scenarios/` | The 25 scenarios, written from public police and news warnings ([`scenarios/README.md`](scenarios/README.md)) |
| `e7/` | The account graph (`one_step.py`, `service.py`) and its replays |
| `sim/` | Simulated users, test set v2 (`sim/cases_v2/`), chat experiment runners ([`sim/README.md`](sim/README.md)) |
| `e1/`, `e6/`, `teacher/` | Image experiments and the fine-tune; classifier experiments and reports; teacher dialogues |
| `deploy/` | Deployment: compose file, HTTPS proxy, watcher, GPU-box scripts ([`deploy/README.md`](deploy/README.md)) |
| `tests/` | Unit and API tests, no model calls |
| `results/` | Rows behind the headline numbers, with the command that prints each ([`results/README.md`](results/README.md)) |
| `docs/` | Rules declared before each experiment, design decisions, the first graph design |

What the team considers its strongest parts:

- Most keep-or-drop rules were written before the run, and the record says where one was changed after a result.
- A 4B open model fine-tuned on a teacher's dialogues misses fewer scams than the paid model it replaces
  ([E13](EXPERIMENTS.md#e13-lora-fine-tune-of-qwen3-4b-as-the-chat-model-runs-a-b-c),
  [E17](EXPERIMENTS.md#e17-chat-models-with-the-account-line-the-product-sends)).
- Every failure path ends in a finished session; each one was injected in a rehearsal
  ([D2](EXPERIMENTS.md#d2-deployment-rehearsal)).

## How to run

Local, with a Gemini key in `.env` (copy `.env.example`):

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.lock
./run_app.sh                         # http://localhost:8000/ ; staff page /web/staff.html
.venv/bin/python -m pytest -q        # tests, no model calls
```

Without the GPU box the chat runs on `gemini-3.5-flash-lite` and the reader skips the OCR cross-check.

Docker compose (app, HTTPS proxy, watcher, tunnel end): `docker compose up -d` after filling `.env`. The GPU box
(fine-tuned chat model on vLLM and the OCR service) dials the app box through an SSH tunnel. The full runbook is
[`deploy/README.md`](deploy/README.md).

Experiments need extra packages (`requirements-eval.txt`, `requirements-ocr.txt`) and data that is not in the
repository; each section of `EXPERIMENTS.md` gives its command.

## Technologies

- **App:** Python 3.12, FastAPI, Starlette, Uvicorn, Pydantic, SQLite, plain HTML and JavaScript.
- **Models:** LangChain chat models over the Gemini, Anthropic and OpenAI-compatible APIs; vLLM 0.34 serving
  `Qwen/Qwen3-4B-Instruct-2507` with a LoRA adapter trained with PEFT; PP-OCRv6 (PaddleOCR) for the cross-check;
  Jev (TypeSafe) for the optional queue score.
- **Graph:** NetworkX, NumPy, SciPy.
- **Deployment:** Docker Compose, Caddy, an SSH reverse tunnel, a watcher with healthchecks.io pings.
- Licences: [`NOTICE.md`](NOTICE.md).

## Declarations

| Item | Content |
|---|---|
| Pre-existing assets | None. The first commit is dated 22 Nov 2026 |
| Fonts | MoMo Trust Sans and MoMo Trust Display, SIL Open Font License (`web/fonts/`) |
| Open models | `Qwen/Qwen3-4B-Instruct-2507` (Apache-2.0), fine-tuned by the team; PP-OCRv6. Tried in experiments only: Qwen3-VL 2B and 4B, Qwen3.5 4B, Qwen3 8B and 14B, Gemma 4 E4B, GLM-OCR, MinerU 2.5 Pro, PaddleOCR-VL 1.6, PhoBERT-base-v2, multilingual-e5 |
| Closed models and APIs | In the product: `gemini-3.5-flash-lite`, `claude-haiku-5-5`, Jev (optional). In experiments: other Gemini, OpenAI and Claude models as references and to write synthetic stories and test cases; a Claude model as the teacher for the fine-tune; `gemini-nano-banana-2.1` for synthetic screenshots |
| Data | Synthetic, written by the team's scripts and by the models above. 56 real scam screenshots and 89 real case reports published by police and news sites, used only for scoring, not redistributed |
| Hardware | A GPU server lent by a member's employer (RTX 4060 Ti 16 GB) for most experiments and the fine-tune; rented GPUs for one LoRA run and a speed test |

<!-- TEAM AND AI WORKFLOW: planner -->

## Known limits

- No real users. Every chat number comes from an LLM playing the customer, which is told the scenario's description.
- Test cases and training stories come from the same generator; 231 of the 475 test cases share a story table with
  a training story. There is no out-of-distribution test.
- The 56 real screenshots were read error by error during development, so they are no longer a clean test.
- The graph is measured on a synthetic world written by the same team as the rule.
- A customer coached by the scammer was never simulated (E8).
- Most configurations were run once.

## Glossary

| Term | Meaning |
|---|---|
| Scenario (`kich_ban`) | One of the 25 situations in `scenarios/`: 15 scam, 10 ordinary |
| Look-alike | An ordinary scenario that resembles a scam, named in its `doi_chieu_voi` key |
| `giong_chieu_lua`, `giong_binh_thuong`, `chua_du_can_cu` | The three conclusions: looks like a scam, looks ordinary, not enough evidence |
| Account label (`nhan`) | `moi` new, `dang_bi_bao_cao` reported (yellow), `da_xac_nhan` confirmed by staff (red), `quen` familiar |
| Light yellow (`vàng nhạt`) | An account one customer concluded was a scam; only that customer is warned again |
| Story table (`bang_that`) | The case's true facts; the product fills its own copy from the chat for the staff report |
| Account line | The line the chat model gets about the receiving account: label, type, name match |
| Test set v2 | `sim/cases_v2/`, 475 cases, from T6 on |
| The 430 | Test set v2 without the 45 cases rewritten in T6 Part A2 |
| Teacher | The large model whose dialogues trained the student (T5) |
| Run A, B, C | The three fine-tune runs of E13; Run C epoch 2 is in the product |
| Q-known, Q-unknown, F-unknown | The E17 arms: fine-tuned model with the name match known or unknown; `gemini-3.5-flash-lite` with it unknown |
| M1, M2, M3 | Rules for the open screenshot reader (E4), open chat model (E5) and CPU classifier (E6) |
| M4 | The account graph (one-step rule) |
| E1b, T1b, T4b | Follow-ups of E1, T1 and T4, in the same section |
| U3a, U3b | The money-flow rule (rejected) and the demo world, in U3 |
| Part A2, B2, C, D | Parts of T6: rewrite of 45 cases, simulated-user fix, baseline, image-model trial |
| Session warning | The graph warning for one session; writes nothing |
| Graph floor | With a session warning, an ordinary guess ends "chưa đủ căn cứ" |
| Jev | TypeSafe's typed-decision API; in the product only an optional staff-queue score |
| GPU box | The rented machine that serves the fine-tuned model and the OCR service |
