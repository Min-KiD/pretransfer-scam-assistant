# sim/: simulated users, test cases and chat experiment runners

An LLM plays the customer from a case file (true scenario, story table, persona, opening message); the assistant
under test chats with it; code scores the final guess. Every chat number in `EXPERIMENTS.md` comes from here. The
simulator imports the product's chat prompt, account line and scenario loader from `core/`. Two links tie what was
measured to what ships. (a) The simulator on this tree builds the same bytes as on the tree the E17 runs used
(`tests/test_name_match.py`, 1,900 prompts). (b) The product builds its chat prompt from the same template
(`tests/test_chat.py` pins the template and one rendered prompt) and differs in two declared ways: a screenshot adds
a block the E17 runs did not have (E10 measured that flow), and a `<` in customer text is sent as `＜` (S1; no
measured conversation contains one).

## Case sets

| Set | Count | Written by | Seed | Used by | Regenerate |
|---|---|---|---|---|---|
| `cases/` (catalogue v1) | 300 (15 scenarios x 20; 220 scam, 80 ordinary) | `gemini-3.5-flash-lite` | 20261121 (cases 0-4, the E2 set), 20261122 (cases 5-19, added for E5) | E2, E3, E5, E10, E11 | frozen record; `python -m sim.cases` writes only missing files |
| `cases_d.jsonl` | 300 (20 per v1 scenario) | deterministic, from synthetic screenshots in `data/E4` | fixed in `cases_d.py` | E10 Part D (merged or split image flow) | `python -m sim.cases_d` (needs `data/E4`) |
| `cases_v2/` (test set v2) | 475 (15 per scam scenario, 25 per ordinary; 225 scam, 250 ordinary) | tables by `sim.cases.make_case`; purpose lines and openings by `gpt-6.2-sol` | 20261128 | T6 onward: E12, E13, E16, E17, T1, U2 | frozen; `python -m sim.t6_cases` then `--a2` reproduces the writing calls |
| `cases_v2/_replaced/` | the 45 cases as they were before T6 Part A2, plus their purpose lines (`_viec.json`) | as above | as above | the "with the 45 originals" figure in T6 | frozen |
| `cases_v2/_dropped.json` | 1 ordinary case dropped by the re-read | `gpt-6.2-sol` re-read | as above | T6 | frozen |
| `cases_v2/_viec.json` | purpose lines per scenario (25 keys) | `gpt-6.2-sol` | as above | T6 | frozen |
| `cases_v2/_cost.json` | spend of the T6 writing calls (569 calls, 1.33 USD) | | | T6 | written by `sim.t6_cases` |

Seeds are arbitrary integers written like dates; they are not run dates (test set v2, seed 20261128, was committed
on 26 Nov).

**`cases/` is known to be noisy.** Its account labels were drawn at random from five values for both groups, so 24 of
its 80 ordinary cases carry a staff-confirmed scam label, and some story tables contradict themselves. False-alarm
figures on it are weak. It is kept so the E2 to E11 numbers can be rerun; every later chat number uses `cases_v2/`.

## Keys of a case file

| Key | Meaning |
|---|---|
| `id` | `<scenario>__<n>` |
| `kich_ban`, `nhom` | true scenario; group `lua_dao` (scam) or `binh_thuong` (ordinary) |
| `tinh_cach` | the simulated user's persona |
| `viec` | the purpose line: what the money is for, in the user's words (v2) |
| `bang_that` | the story table: the true value of every field the assistant may ask about |
| `tai_khoan` | the receiving account as the product would see it: label (`nhan_tai_khoan`), type, name match |
| `tin_mo_dau` | the opening message |
| `sinh_boi` | which model wrote the text, with token counts |
| `doc_lai` | the `gpt-6.2-sol` re-read of an ordinary opening (v2) |
| `vong` | the writing round that produced the case (v2) |
| `a2` | present on the 45 cases rewritten in T6 Part A2 |

## Scripts

| File | Experiment | Needs beyond the archive | Command |
|---|---|---|---|
| `run.py` | E2, E3; also the chat loop every later runner uses (`run_tu_do`) | API keys | `python -m sim.run --fresh --cap-usd 2` |
| `perfect.py` | E2 ceiling, a perfect answerer | nothing (no model call) | `python -m sim.perfect` |
| `fill_eval.py` | T2 table fill | API keys | `python -m sim.fill_eval --dev` |
| `cases.py` | v1 cases; `make_case` also draws every v2 and training table | API keys for the opening text | `python -m sim.cases` |
| `entropy_session.py` | E2's code-picked questions (`tinh_toan`), experiment-only copy of a session | nothing | imported by `run.py` |
| `e5.py` | E5, and every chat run since (E10, E11, E12, E13, E17) | API keys; a vLLM server for `local:` models | `python -m sim.e5 --models <m> --cases sim/cases_v2 --order-seed <seed>` |
| `e10_d.py`, `cases_d.py` | E10 Part D | `data/E4` (synthetic screenshots, not in the archive), API keys | `python -m sim.e10_d --arms no_image,split,split2,merged` |
| `e11.py` | E11 report | the E5 and E11 sessions (not in the archive) | `python -m sim.e11` |
| `e6_data.py` | stories for the E6 and T4b classifiers | API keys; writes `data/E6/` | `python -m sim.e6_data` |
| `t6_cases.py` | T6 Part A and A2 | `OPENAI_API_KEY` | `python -m sim.t6_cases`, `python -m sim.t6_cases --a2` |
| `t6_victim_check.py` | T6 Part B2 | `data/E6/cases_v2.jsonl` (not in the archive), API keys | `python -m sim.t6_victim_check` |
| `e16_jev.py` | E16 | Jev key, API keys | `python -m sim.e16_jev` |
| `e17_jev.py` | E17 Parts 3 and 4 | Jev key; the E17 sessions (in `results/E17/`) | `python -m sim.e17_jev` |

What runs from the archive alone, with API keys: `sim.e5` and `sim.run` on `cases/` or `cases_v2/`, `sim.perfect`,
`sim.fill_eval --dev`. Results land in `experiments/<id>/`, which is not shipped; the rows behind the headline numbers
are in `results/`.

## Other files

- `viec_dang_lam.yaml`: 3-4 purpose lines per scenario for training stories (T4b), written on 2026-11-26 by the
  team's AI coding assistant from each scenario's `mo_ta` and `cac_buoc`.
- `gia_tri_bang_loi.yaml`: story-table values in plain Vietnamese, shown to the story writer and the simulated user
  (T4b).
