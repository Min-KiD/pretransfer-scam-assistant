"""The account graph: the product's rule and the experiments that measured it (EXPERIMENTS.md, E7 and M4).

The app runs three modules of this folder: `service.py` (imported by app/main.py and app/seed.py), which uses
`one_step.py` (the warning rule) and `graph_engine.py` (clue normalisation, masking, PPR and Louvain for the staff
view). Everything else is offline experiment code that the app never imports:
- `gen_graph.py`: the synthetic account world (writes e7-synth-v2 data; `load_dataset`, `require_v2`), with the chat
  verdict tables it draws from (`chat_confusion.py`, `chat_confusion.json`);
- `onestep_replay.py`: replay of the shipped rule on the synthetic world (EXPERIMENTS.md, M4);
- `eval.py`, `flow_eval.py`, `models.py`, `report.py`: the first graph design's benchmark (EXPERIMENTS.md, E7);
  the first three need scikit-learn (requirements-eval.txt);
- `gen_transfers.py`, `money.py`, `money_replay.py`: the money-flow rule, rejected (EXPERIMENTS.md, U3).

The folder keeps its experiment id as its name: the replays import the same `one_step.py` the app runs, so what was
measured and what ships are the same files.
"""
