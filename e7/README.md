# e7: the account graph

## What the app runs

The app imports these modules of this folder and one file:

- `service.py` (imported by `app/main.py` and `app/seed.py`): labels, warnings and the staff view;
- `multigraph.py`: the four-edge graph, propagation, shortest paths and Louvain groups;
- `scorer.py`: loads `artifacts/graph_gbdt.joblib` and scores a row (the fallback formula runs, under its own name,
  if the file is missing or fails);
- `worker.py`: the runtime that keeps the graph in RAM and loads it again after every change;
- `one_step.py`: the one-step rule, one path of the persistent yellow (constants in `service.py`, `ONE_STEP`);
- `graph_engine.py`: clue normalisation, masking and the public-hub filter.

Everything else is offline experiment code the app never imports:

| Module | What it is |
|---|---|
| `gen_graph.py`, `chat_confusion.py`, `chat_confusion.json` | the synthetic account world, schema `e7-synth-v2`, and the measured chat-verdict tables it draws from |
| `onestep_replay.py` | replay of the one-step rule of M4 (EXPERIMENTS.md, M4) |
| `train_gbdt.py`, `shipped_replay.py` | training of the artifact, and the replay of the shipped session warning (EXPERIMENTS.md, M5) |
| `eval.py`, `flow_eval.py`, `models.py`, `report.py` | benchmark of the first graph design (EXPERIMENTS.md, E7) |
| `gen_transfers.py`, `money.py`, `money_replay.py` | the money-flow rule, rejected (EXPERIMENTS.md, U3) |

## Regenerating the numbers

Run from the repository root with the app's environment (`requirements.lock`). Steps 1 to 4, 7 and 8 are
deterministic: the same command writes the same bytes. Step 5 is not (below). Step 6 writes a new `trained_at` time
into the artifact on every run, so its bytes differ; whether two runs give the same model was not checked. `data/` is git-ignored; nothing below is committed. Times are
on a laptop CPU.

1. **Synthetic world** (standard library and the scenario catalogue only; about 2 s, 35 MB):

   ```bash
   python -m e7.gen_graph --preset base s2_high_heterophily holdout_mixed
   ```

   For the M5 training and replay the holdout preset needs the seed `ensure_datasets` uses, 20261127, which differs from
   the preset's own seed (20261203, used by M4 and U2): run the first command with `--preset base s2_high_heterophily`
   and then `python -m e7.gen_graph --preset holdout_mixed --seed 20261127`, and run step 2 after it. Steps 3 and 4
   (the byte-for-byte results of M4 and U3) need the preset's own seed: write `holdout_mixed` again with the plain
   command before them.

   Writes `data/E7/<preset>/` (`accounts`, `entities`, `reports`, `label_events`, `staff_calendar` as JSONL,
   `public_entities.json`, `graph_manifest.json` with the seed and a sha256 per file, `sample_preview.json`). Each
   preset has its own seed (`SEEDS` in `gen_graph.py`); `--seed` and `--out` override it for one preset. The other
   presets in `PRESETS` are generated the same way.

2. **Mock transfers** (standard library; reads step 1; about 3 s, 35 MB):

   ```bash
   python -m e7.gen_transfers
   ```

   Writes `data/E7T/<preset>/transfers.jsonl` for the three presets.

3. **Replay of the one-step rule** (numpy; reads step 1; about 10 s):

   ```bash
   python -m e7.onestep_replay
   ```

   Prints one JSON line per preset. `shipped_own_tau.tau` is the threshold each preset gives on days 56-70; the
   comment above `ONE_STEP` in `service.py` says how the app's threshold follows from them.

4. **Money-flow replay** (reads steps 1 and 2; about 10 s, 0.6 GB memory):

   ```bash
   python -m e7.money_replay
   ```

   Writes `data/U3/replay.jsonl` and prints the same lines.

5. **First graph design's benchmark** (needs `requirements-eval.txt`: scikit-learn; reads step 1; about 1.5 min
   and 1.1 GB memory per preset with the flow replay):

   ```bash
   python -m e7.eval --data-dir data/E7 [--only base] [--no-flow]
   ```

   Writes `data/E7_eval/results.json` and `data/E7_eval/report.md` (`python -m e7.report` renders the report again
   from the JSON). `--no-flow` skips the customer-session and staff-queue replay of `flow_eval.py`. Unlike the other
   steps, the output is not the same bytes on every run: it records run times (`fit_ms`, `infer_ms`, the `CPU ms`
   column), and some of its scores depend on the installed scikit-learn and networkx versions (EXPERIMENTS.md, E7).

6. **Training** (scikit-learn; reads steps 1 and 2; about 2 min with `OMP_NUM_THREADS=1`):

   ```bash
   python -m e7.train_gbdt
   ```

   Writes `e7/artifacts/graph_gbdt.joblib` (the file the app loads) and prints its metrics. The file carries the
   scikit-learn version and a `trained_at` time, so it is never byte for byte the same. The backup accounts
   in the training and test sets are made up by `augment_backup_accounts` from the generator's ring and scam labels
   (EXPERIMENTS.md, M5).

7. **Replay of the shipped session warning** (reads steps 1 and 2 and the artifact; about 2 min):

   ```bash
   python -m e7.shipped_replay
   ```

   Writes `results/graph_scorer/replay.jsonl` and prints it. Run it after step 6 if the artifact was written again.

8. **Demo world** (reads `data/E7/base` and `data/E7T/base/transfers.jsonl`; about 2 s):

   ```bash
   python -m app.build_world
   ```

   Writes `app/demo_world.json`, the file the seed loads (`--out` writes elsewhere). Steps 1 and 2 reproduce the
   tracked file byte for byte.

Tests: `tests/test_one_step.py`, `tests/test_money.py`, `tests/test_m4.py`, `tests/test_multigraph_upgrade.py`,
`tests/test_scorer_fallback.py` run in the app's environment;
`tests/test_e7.py` needs `requirements-eval.txt` and skips without it.
