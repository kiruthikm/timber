# Working on this repository

Timber 2.0: logs are measured on the ground by phone, recognised again by their own wood (TimberID), and followed onto trucks.
Read [ARCHITECTURE.md](ARCHITECTURE.md) first; [IMPLEMENTATION_STATUS.md](IMPLEMENTATION_STATUS.md) says what is finished, what is proven and what comes next.

## Commands

```powershell
.\.venv\Scripts\python.exe -m uvicorn src.api:app --host 127.0.0.1 --port 8000   # always from this folder: models are found from here
.\.venv\Scripts\python.exe -m pytest -q tests/test_yard_dispatch.py              # one file
.\.venv\Scripts\python.exe -m pytest -q                                           # all, about 15 minutes in one go
.\.venv\Scripts\python.exe -m pytest -q --ignore=tests/test_screens.py            # without the browser
.\.venv\Scripts\python.exe scripts/field_study.py score data/private/study-1      # measured results, on real photos
```

- All tests at once in several processes need more than 8 GB. Run at most three parts beside each other, and `tests/test_screens.py` (real Chrome or Edge) by itself.
- `TIMBER_TEST_POSTGRES_URL=postgresql://...` runs the same tests on Postgres. Do that after a change of `storage.py`, `database.py` or any SQL.
- There is no build step and no linter installed. `node --check src/static/phone/<file>.js` finds slips in the scripts. `TIMBER_TEST_PICTURES=<folder>` keeps pictures of every screen.
- Python is 3.14 here and 3.11 in CI and Docker. Do not use syntax newer than 3.11.

## Rules that are not negotiable

1. **Never mix up** verified (the wood was recognised), confirmed (a person said so) and inferred (concluded from the ground). Not in names, totals, colours or exports.
2. **Never force a match.** Unknown, ambiguous and unreadable are answers. No percentages for a match: it is a count of agreeing points.
3. **Ground measurements are the authority.** Nothing read from a truck photo changes a log's size.
4. **No invented figures.** A number in the documents or on a screen comes from a run that can be repeated, with the count behind it. Made-up test pictures prove geometry and rules, never accuracy.
5. **Nothing is overwritten.** A change is a new row with a name, a time and, for anything commercial, a reason. Never edit an applied step of `MIGRATIONS` or a formula in `FORMULAS`: add a new one.
6. **No private data in git, tests or documents:** no photos, tally sheets, customers' names, number plates or passwords. Tests use `TN01AB1234`, `SAMPLE`, `Ravi`. Field data lives in `data/private`.
7. **Safety:** never write a text or a step that sends a person near a moving excavator, a hanging log or a loose pile.
8. **Nothing is pushed, and no service is added, without the owner's word.** No new dependency without a measured need.

## How the code is written

- Small modules with one job, plain names, docstrings that say *why*. Comments only for what the code cannot say.
- Text for people is simple English that a yard worker understands: what happened, and what to do. No jargon, no blame, no exclamation marks.
- Refusals are `YardError(message, code)`. The screen acts on the code, the person reads the message.
- Whatever creates something takes a `client_key`; a repeated request must change nothing.
- Photo work never happens inside a database change, because others are waiting. It happens in a job.
- Screens build elements with `el()`; text from people goes in as text, never as HTML.
- New screen files must be listed in `phone_file` in `src/api.py`, in `index.html` and in `FILES` in `sw.js`. A test checks it.
- `tests/yard_kit.py` gives a whole yard in a folder; `tests/yard_scenes.py` draws photos with a known truth; `tests/browser.py` drives a real browser.

## Easy to get wrong

- `models/best.pt` knows `timber` (long sides) and `grapple`. It cannot outline a cut end; MobileSAM does.
- `docs/timberid.md` explains why the limits are 25, 12, 2x and 12%. A lower limit once let a strip of the neighbouring log in the ring look like a match.
- The marker must be level with the wood. Its own picture cannot show that it is not, which is why the size is worked out in two ways.
- `data/outputs` and `data/private` hold the owner's real records. Tests never touch them (`tests/conftest.py`); scripts and trials must not either.
- A truck can only be released as it was shown. `Result.mark()` stands for that: whatever a person must have seen before a release belongs in it.
- Test databases are imported from `tests.stores`, never from `stores`. Two names are two modules, and the clean-up would miss one of them.
- `server_log` is what the app writes about itself. A `log` is always a piece of wood.
- The older consignment code says `load`; the yard says `loading` or `session`. They are different things.
