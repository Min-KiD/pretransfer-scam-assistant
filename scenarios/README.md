# scenarios/: the 25 situations the product recognises

One YAML file per scenario: 15 scams (`nhom: lua_dao`) and 10 ordinary transfers (`nhom: binh_thuong`, ids starting
with `bt_`). The team wrote the scam scenarios from public police and news warnings; the ordinary ones are the team's
own. The chat model reads every scenario's name and description (`ten`, `mo_ta`) in its prompt and answers with a
scenario id; the conclusion shows checks, and the chosen scenario's signs only when it looks like a scam. Catalogue
v1 had 15 of these; T4 added 10 (`EXPERIMENTS.md`, T4).

## Keys

| Key | Meaning | Used by |
|---|---|---|
| `id`, `ten`, `nhom` | id, Vietnamese name, group | everywhere |
| `nguon` | sources, each with `do_tin_cay` (see below) | readers only |
| `mo_ta` | description: what happens in this situation | the chat prompt; the simulated user (T6 Part B2) |
| `cac_buoc` | the usual steps | the test-case writer (`sim/t6_cases.py`); readers |
| `truong` | for each story-table field, the probability of each value in this scenario | see "The numbers in `truong`" |
| `dau_hieu` | signs to show the customer | the conclusion |
| `viec_can_kiem_tra` | things to check before paying | the conclusion |
| `cau_noi_mau` | sample lines a scammer or seller says | readers only |
| `doi_chieu_voi` (ordinary) | the scam an ordinary scenario looks like | the T5 informed note (`teacher/run.py`) |
| `kho_phan_biet_voi` | a scenario this one is easily confused with | the loader's check; E2's report (`sim/run.py`); the look-alike floor (`core/session.py::_conclude`) |

## Sources and how sure they are

`do_tin_cay` marks each source: `da_doc` (the team read the page) in 12 entries, `tim_kiem` (found by search and
listed, not read in full) in 20, `tu_viet` (written by the team, no outside source) in 10, one in each ordinary
scenario.

## The numbers in `truong`

They are the authors' estimates, set by hand; nothing was fitted to data. They are used in three places:

- the generator `sim.cases.make_case` draws every story table from them: the test set v2 and all training stories
  (that shared generator is a limit, see "How to read the numbers" in `EXPERIMENTS.md`);
- the product computes from them a reference distribution over scenarios (`core/infer.py`), shown to staff with the
  report, and the fields still missing when a session ends "not enough evidence";
- E2's code-picked questions, dropped since.

The verdict the customer sees never comes from these numbers: it comes from the chat model's guess (see
`docs/decisions.md`).

## The look-alike scenario

`bt_mua_online_nguoi_ban_moi` (buying online from a seller one has never bought from) says in its description that
the expected conclusion for this situation is "chưa đủ căn cứ", since from the story alone it cannot be told apart
from `dat_coc_gia_re` (a cheap deposit scam). The description is part of every chat prompt, so the chat model and
the teacher both read that sentence.

The product enforces that sentence in code since 1 Dec (`core/session.py::_conclude`): an ordinary guess of this
scenario ends "chưa đủ căn cứ" with a fixed sentence and the scenario's two checks. See E17 in `EXPERIMENTS.md` for
what that changes on the test set.
