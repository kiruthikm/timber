# Timber

Measures every log once, while it lies safely on the ground, and recognises it again on the truck by the wood of its cut
ends. No tags, no special hardware: a phone, a printed marker, and one ordinary PC in the office. Works on the yard's own Wi-Fi, without internet.

*Measure once. Identify naturally. Verify independently.*

> **How far this is proven.** The app is built and tested by about a thousand automatic tests, on drawn photos and in a real browser. On real photos of
> one truck, taken a second apart, every log was recognised and none wrongly. **Not proven yet:** how exactly it measures against a tape, and whether logs
> are recognised days later. That needs a [field study](docs/field_study.md) in the yard. Until then, keep the hand tally beside it.
> Details: [IMPLEMENTATION_STATUS.md](IMPLEMENTATION_STATUS.md).

## In the yard

1. **Measure** (*Measure new log*). Hold the marker flat beside the cut end, level with it. Stand about 3 metres away, square to the end, and take the
   photo. The same for the other end; type the length. The app shows both diameters, takes the smaller one, works out the CFT and gives the log its number.
2. **Load as always.** Any order, any number at a time. Nobody goes near a machine for this app.
3. **Photograph the truck** when it stands still: back, front, sides, and closer where the ends are small. If all logs came from one zone, photograph what is left there too, and type how many logs you count.
4. **Look at the result.** Every log is listed with how the app knows it: *recognised by its wood*, *confirmed by a person*, or *not seen, but gone from
   the zone*. Doubtful ends are shown beside the log they may be, for a person to decide.
5. **Release.** The office approves, with a reason if something is open. The manifest is frozen and downloaded as Excel or CSV, also in the layout of the team's own tally.

A log inside the load that no photo shows is never called recognised.

## Start

Needs Python 3.11 or newer and 8 GB of memory.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1        # Linux and macOS: source .venv/bin/activate
pip install -r requirements.txt
uvicorn src.api:app --host 0.0.0.0 --port 8000
```

Open `http://localhost:8000` on that computer and make the first account. *People and phones* then shows a code to scan with a phone on the same Wi-Fi.
The models for photos (66 MB) are downloaded once, with the first photo. Everything else about running it, such as backups, HTTPS, Postgres, Docker and a graphics card, is in [docs/deployment.md](docs/deployment.md).

Print the marker from `/size-board.pdf` at 100%, measure the black square with a ruler, and glue it to a stiff, matt board.

## Documents

| | |
|---|---|
| [IMPLEMENTATION_STATUS.md](IMPLEMENTATION_STATUS.md) | What is finished, tested and proven; known limits; what comes next |
| [ARCHITECTURE.md](ARCHITECTURE.md) | How it fits together, and why |
| [UPGRADE_PLAN.md](UPGRADE_PLAN.md) | What was there before, the phases, and what would justify heavier models |
| [docs/timberid.md](docs/timberid.md) | How a log is recognised, and every figure measured so far |
| [docs/field_study.md](docs/field_study.md) | How to find out how good it is with 100 of your own logs |
| [docs/deployment.md](docs/deployment.md) | Installing, phones, people, HTTPS, backup, database, settings |
| [docs/photo_and_video_tools.md](docs/photo_and_video_tools.md) | Counting a truck from photos, counting loading videos, reading tags. Guides for their trials: [pilot](docs/pilot_protocol.md), [tape measure](docs/tape_measure_study.md), [video counter](docs/video_counter_validation.md) |
| [CLAUDE.md](CLAUDE.md) | Rules for whoever, or whatever, changes the code |

## The volume

Girth is pi times the diameter, in whole centimetres. ICBM = girth x girth x length / 160000, JAS CBM = ICBM / 0.7854, CFT = ICBM x 35.315. This is the quarter-girth (Hoppus)
rule of the team's own Excel tally; two of those tallies with 260 logs give the same totals to the last digit. Four points of the rule still need the owner's word, and until
`measurement.rule_confirmed` is set the app says so on every manifest: see [UPGRADE_PLAN.md](UPGRADE_PLAN.md#rules-that-need-a-decision-from-the-business).

## In this folder

```text
src/yard/            measuring, TimberID, stock, trucks, reports            src/static/phone/   the screens
src/                 sign-in, database, models, and the older photo and video tools
scripts/             backup, copying to another database, field study, lens, accounts, training and scoring
config/settings.yaml every setting, explained                              tests/              pytest -q
data/                photos, records and results; never in git              models/             the trained video counter
```
