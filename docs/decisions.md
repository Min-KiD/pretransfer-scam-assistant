# Design decisions

The choices a reader may question, each with the reason and the measurement behind it. Numbers link to their
section in [`EXPERIMENTS.md`](../EXPERIMENTS.md).

## Why a 4B model with LoRA, and not only a paid API

- **It misses fewer scams.** With the account line the product sends, the fine-tuned Qwen3-4B calls 3 of 225 scams
  ordinary; `gemini-3.5-flash-lite` calls 15 of 225 under the same condition, at the same right-scenario rate (87.8%
  against 88.4%, paired difference -0.6 points [-4.0, +2.7]). Every scam the 4B model misses, the paid model misses too
  (E17).
- **The untrained 4B model is far behind** (69.1% right, 32 of 225 scams called ordinary, E12). The gain comes from the
  teacher's dialogues (T5, E13).
- **The paid models stay as fallback.** If the GPU box is down or slow (8 s timeout), the turn goes to
  `gemini-3.5-flash-lite`, then `claude-haiku-5-5`. Unit tests cover a local model that is down, hangs or is skipped,
  and every model down (`tests/test_fallback.py`); the rehearsal injected five faults: no GPU box, vLLM killed, OCR
  service killed, tunnel cut, frozen box (D2).
- **Cost of the choice:** a rented GPU, and about 1.7 s per turn against 0.9 s for `gemini-3.5-flash-lite` (E13).
  The fine-tune was scored on test set v2 twice, and the decision to train Run C followed Run B's result (E13).

## Why the verdict is fixed by code and the model writes around it

- The chat model returns a scenario guess. Code maps it to one of three levels (`core/session.py::_conclude`): a scam
  scenario gives `giong_chieu_lua`, an ordinary one `giong_binh_thuong`, anything else `chua_du_can_cu`.
- Code then applies the floors: a staff-confirmed receiver, a graph warning (a clue of the session or a graph-yellow
  receiver) or an early stop never ends "looks ordinary", and since 1 Dec neither does an ordinary guess of a
  scenario whose file says it cannot be told apart from a scam (`kho_phan_biet_voi`; one scenario, E17). The writing
  model gets the level, the matched scenario and the evidence as input and only words the explanation; the page shows
  the level from the code, not from the text. A graph warning and the look-alike floor use fixed words, with no model
  call.
- So a model's wording cannot change the level, every rule is testable without a model (`tests/test_session.py`,
  `tests/test_graph_floor.py`, `tests/test_look_alike_floor.py`), and if the writing model fails a template text is
  shown instead.

## Why warn and never block

- The product answers "does this look like a known scam?" from a story told by the customer. It is wrong sometimes:
  4 of 250 ordinary transfers are called a scam and 3 of 225 scams ordinary, with simulated users (E17). A block on
  that basis would stop real payments.
- The customer keeps the decision, including "Vẫn chuyển" on a confirmed account. Blocking a confirmed account is a
  wallet policy, outside this product.
- What the product adds is information at the right moment, and a report that lets staff act for the next sender.

## Why at most three questions

- The limit was set in the first design (catalogue v1), to keep the check short at the payment step. It was not
  tuned, and the time a customer needs was not measured; one model turn takes about 1.7 s (E13). Every chat
  experiment scores "right scenario after 3 questions" (E2 onward).
- In practice the product asks fewer: 0.92 questions per session on average with the name match unknown; 3
  questions in 7 of 475 sessions under the E13 condition (E13, E17).
- The customer can stop at any time ("Dừng, tôi muốn chuyển"); replayed, a stop after the first answer still flags 204
  of 225 scams and never says "looks ordinary" (U2).

## Why one step from confirmed accounts, not PageRank or a classifier (M4; replaced for the session warning on 3 Dec)

This was the reasoning for M4. On 3 Dec the product owner moved the session warning to a trained scorer over the same
clues plus backup accounts and money flow (M5 in `EXPERIMENTS.md`), because it warned fewer ordinary sessions on all three
presets (37 to 19, 48 to 18, 18 to 11) at about the same share of scam sessions. The one-step rule stays as one path of
the persistent yellow. The points below were true of M4 and are kept as the record.

- **Same result, simpler rule.** The first design's personalised PageRank looked better than its one-step baseline,
  but the baseline lacked the rarity weight and threshold PPR had. Given the same weight and threshold, one step
  matches PPR (base preset: 93.6% of scam sessions warned at 2.00% of ordinary, PPR 94.7% at 2.27%) (E7).
- **The classifier's score was not the graph's.** The account classifier's PR-AUC of 0.99 came from the averaged chat
  verdict; the PPR weight chosen on validation (`ppr_gamma`) is 0 in 11 of 11 presets with the review's library
  versions and in 10 of 11 with the versions the archive pins (E7).
- **It can be explained to staff and to the customer:** a phone number or link from the customer's story or
  screenshot also appears in reports about a staff-confirmed account. PPR still orders the staff view, where
  explanation matters less.
- **Red comes only from staff.** The graph raises a session warning and, with reports from two sessions, a yellow
  that orders staff review (M4).

## Why the CPU classifier is not in the product

- It met its rule on catalogue v1 (E6) but not on test set v2: behind `gemini-3.5-flash-lite` it disagrees with
  29-36% of the right conclusions at any confidence, so as a second opinion it would mostly cast doubt on right
  answers (T6). The product never imports `e6/`.

## Why the money-flow rule was rejected (and why money flow still never promotes an account)

- Its rule, set in advance, asked for at least 5 more points of scam sessions warned on 2 of 3 presets. It added
  0.42 to 1.20 points (U3a).
- The scams it cannot reach are rings with no confirmed account and hijacked accounts; money from a red account says
  nothing about them. Transfer history is shown as facts in the account profile; since M5 it is also a feature of the trained scorer, but a
  review on 3 Dec found a new account paid once by a confirmed account turning yellow, so money flow no longer counts
  toward the persistent yellow.

## Why two different customers before an account turns yellow

- With one customer enough, 62-65 ordinary accounts per preset ended yellow for everyone in the replay; with two,
  0-1 (U2).
- The light-yellow middle option keeps the reach: the customer who reported is warned again, others get a neutral
  notice and the chat, and scam sessions reached stay identical to the old rule (93.2%, 93.8%, 90.7% on the three
  presets) (U2).

## Why Vietnamese identifiers and experiment-named packages were kept

- The measured prompts and the shipped prompts are tied by two links. (a) The simulator on this tree builds the same
  bytes as on the tree the E17 runs used (`tests/test_name_match.py`, 1,900 prompts); the chat runs up to E17 were
  made while the prompt lived in `sim/run.py`, and it moved to `core/chat.py` on 29 Nov unchanged. (b) The product
  builds its chat prompt from the same template (`tests/test_chat.py` pins the template and one rendered prompt) and
  differs in two declared ways: a screenshot adds a block the E17 runs did not have (E10 measured that flow), and a
  `<` in customer text is sent as `＜` (S1; no measured conversation contains one). The session warning the app runs is
  `e7/service.py::session_warning_holds`, the function `e7/shipped_replay.py` measured, and the one-step path of the
  persistent yellow is `e7/one_step.py`; the OCR service on the GPU box is `e1/ocr_service.py`, the one E14
  measured.
- Renaming packages or fields after the measurements would break that link and every stored row (`results/` uses
  the same keys). Identifiers follow the scenario files, which are written in Vietnamese for Vietnamese users:
  `kich_ban` (scenario), `bang_that` (story table), `nhan` (account label). The README glossary translates them.
