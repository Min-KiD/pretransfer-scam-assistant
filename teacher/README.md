# teacher/: teacher dialogues for the fine-tune (T5)

A large model plays the assistant on stories whose scenario is known; its turns become the training targets of the
4B chat model (E13). The teacher saw exactly the prompt the product's chat loop sends (`sim/run.py::run_tu_do`,
which builds it from `core/`); `check_prompt.py` checks that.

**How it ran, and why it cannot be rerun from this tree.** The teacher was a Claude model inside the AI coding
assistant's session (a subscription, not the Claude API). `run.py` was loaded into that session's Python kernel and
calls the kernel's `completion()` function, which does not exist outside it. The kernel could not import the
repository, so `helper.py` runs as a separate process and answers over JSON lines: it builds prompts with the
objects of `sim/run.py`, runs the Gemini simulated user, and keeps the spend. Every stored turn records the model id
that answered; turns from another model were discarded. The two constants that pinned the model during the runs
(`TEACHER_TIER`, `REQUIRE_MODEL` in `run.py`) are left unset in the tree.

| File | What it does | Needs beyond the archive |
|---|---|---|
| `run.py` | the session loop with the teacher call, the keep rule (`keep_reason`), the informed note for recovered sessions (`RECOVER_NOTE`), and `write_training_files` | the coding assistant's kernel; `data/T5/`; API key for the simulated user |
| `helper.py` | prompt builder, simulated user, session plan (2,050 stories, then 800 more with seed 20261129), spend cap | `data/E6/cases_v2.jsonl` (the T4b stories); API key |
| `check_prompt.py` | asserts the teacher prompts equal what `sim.run.run_tu_do` sends | `data/E6/cases.jsonl` |

**Keep rule.** `keep_reason` keeps a session whose conclusion is the right scenario, and a
`bt_mua_online_nguoi_ban_moi` session that ends "not enough evidence" (`CHUA_DU_OK`). Other ordinary sessions that
end "not enough evidence" are written apart (`train_chua_du.jsonl`); after the first teacher data was seen, the team
decided to add them to training as a safe outcome (`docs/declared-rules.md`). What the final training file contains
is counted in `EXPERIMENTS.md`, E13.

**Recovered sessions.** For a session the teacher got wrong, one call is told the true scenario only to choose the
question; a blind call then decides, and the session is kept only if the blind conclusion is right. The stored prompt
is the normal one, without the note.

**Not in the archive:** the teacher outputs and training files (`data/T5/`), and the step that joined
`train_final.jsonl` and `train_extra.jsonl` into `train_final2.jsonl` and checked it for leaks (E13 describes those
checks).
