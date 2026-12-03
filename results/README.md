# Result rows

The rows behind the numbers the README quotes, and behind the main chat tables of `EXPERIMENTS.md`. Everything here
is synthetic: simulated cases, simulated users, a synthetic account world. No real screenshot or real case text is
included. Names inside the conversations belong to made-up characters of the test cases.

## Chat sessions on test set v2

One JSON line per session: `case` (file in `sim/cases_v2/`), `kich_ban` (true scenario), `nhom` (`lua_dao` scam or
`binh_thuong` ordinary), `preds` (the guess after each turn), `turns`, `n_asked`. The last guess is what the tables
count; in the product the floors (`core/session.py::_conclude`) can turn an ordinary last guess into "chưa đủ căn
cứ". `results/score.py` counts guesses only, so the stored files and every number it prints are unchanged by the
floors.

| File | Experiment | Chat model |
|---|---|---|
| `E17/q_unknown/sessions.jsonl` | E17 Q-unknown (the product's condition) | Run C epoch 2, name match not known |
| `E17/q_known/sessions.jsonl` | E17 Q-known (control) | Run C epoch 2, name match as in the case |
| `E17/f_unknown/sessions.jsonl` | E17 F-unknown | `gemini-3.5-flash-lite`, name match not known |
| `E13/run_c/sessions.jsonl` | E13 Run C | Run C epoch 2, name match as in the case |
| `E13/run_b/sessions.jsonl` | E13 Run B | Run B epoch 1, name match as in the case |
| `E12/sessions.jsonl` | E12 | untrained Qwen3-4B |
| `T6/sessions.jsonl` | T6 Part C baseline | `gemini-3.5-flash-lite` |

Every chat number in those sections (right scenario on 475 and on the 430, scams called ordinary, "not enough
evidence", ordinary flagged, questions per session, the split by account label, the split by shared story table) is
printed by:

```bash
python results/score.py results/E17/q_unknown/sessions.jsonl   # or any file above; no argument prints the usage
python results/score.py --pair results/E17/q_unknown/sessions.jsonl results/E17/f_unknown/sessions.jsonl
```

`--pair` prints, on all cases and on each half of the split, the scams only one of the two runs calls ordinary and
the cases only one gets right.

## Account graph

`graph_scorer/replay.jsonl`: one JSON line per preset, the replay of the session warning the app ships against the
one-step rule (EXPERIMENTS.md, M5). Written by `python -m e7.shipped_replay` after `python -m e7.train_gbdt`, on the data of these commands (the
`holdout_mixed` seed is 20261127, not the preset's own 20261203, which gives a different draw):

```bash
python -m e7.gen_graph --preset base s2_high_heterophily
python -m e7.gen_graph --preset holdout_mixed --seed 20261127
python -m e7.gen_transfers && python -m e7.train_gbdt && python -m e7.shipped_replay
```

The byte-for-byte checks of `U2` and `U3` below need the preset's own seed for `holdout_mixed`: write it again with
`python -m e7.gen_graph --preset holdout_mixed` before them.

`shared_tables.txt` lists the 231 test cases whose (scenario, story table) equals that of a story in the Run C
training file, written by `python -m teacher.check_train_file --shared-out results/shared_tables.txt` (needs the
training data, not in the archive).

## Account-graph replays

Three JSON lines each, one per preset (`base`, `s2_high_heterophily`, `holdout_mixed`). A measure is written
`[percent, count, total]` (M4, U2) or `[count, total, percent]` (U3) over day 71-90 sessions.

| File | Section | Where the quoted numbers are |
|---|---|---|
| `M4/replay.jsonl` | M4 | `shipped_app_tau.no_m4` and `.m4`: scam and ordinary sessions warned without and with the graph at the product's threshold 0.1667; `graph_yellow_end` |
| `U2/replay.jsonl` | U2 | `shipped_app_tau` (old rule), `two_customers_app_tau.m4` (two customers only), `two_customers_app_tau.m4_light` (light yellow, shipped) |
| `U3/replay.jsonl` | U3a | `T_pick_days_56_70`, `T_grid_days_56_70`, `two_customers.table` (labels only, plus graph, plus money) |

```bash
python -c "import json; [print(r['preset'], r['shipped_app_tau']['m4']) for r in map(json.loads, open('results/M4/replay.jsonl'))]"
```

The world data these replays read (`e7-synth-v2`) is not in the archive; its generator is (`e7/gen_graph.py`,
[`e7/README.md`](../e7/README.md)). From the repository root, with the app's environment, this regenerates the world
(about 2 s) and checks two of the files above byte for byte (no output from `cmp` means equal; checked on 1 Dec 2026):

```bash
python -m e7.gen_graph --preset base s2_high_heterophily holdout_mixed
python -m e7.onestep_replay | cmp - results/U2/replay.jsonl
python -m e7.gen_transfers && python -m e7.money_replay > /dev/null && cmp data/U3/replay.jsonl results/U3/replay.jsonl
```

The fields of `M4/replay.jsonl` all appear, with the same values, in the U2 output (the U2 run added fields).
