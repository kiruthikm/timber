# Upgrade plan: Timber 2.0

Goal: measure every log once, while it lies safely on the ground, recognise it later by its own wood
(TimberID), and check what went onto a truck without changing how the excavator loads.

*Measure once. Identify naturally. Verify independently.*

This file is the plan. What is done, tested and proven is in [IMPLEMENTATION_STATUS.md](IMPLEMENTATION_STATUS.md),
how it fits together is in [ARCHITECTURE.md](ARCHITECTURE.md).

## Phase 0: what the audit found (29 December 2026)

Before any change the test suite gave **680 passed, 6 skipped** (5 need a Postgres, 1 needs a photo that is not in git).

| Area | What is there | Decision |
|---|---|---|
| Backend | FastAPI, one process, `src/api.py` with 50 routes, slow work in a thread pool | Keep. New routes go in their own router |
| Frontend | Plain JavaScript and CSS, no build step, phone and office layouts | Keep the approach, add new screens |
| Sign-in | `src/login.py`: every address closed until signed in, yard and office roles | Reuse. Operators are these accounts |
| Database | One `records` table of JSON texts, on SQLite or Postgres (`src/storage.py`) | Reuse the connection, locking and choice of database; add real tables beside it |
| Volume | Quarter girth (Hoppus). The tally sheet rounds the girth to a whole cm first: ICBM = girth² x length / 160000, CFT = ICBM x 35.315 (`src/export_xlsx.py`) | Reuse unchanged, and give it a version number |
| Size board | ArUco markers, 15 cm (`src/reference_board.py`). One scale per photo, no correction for a tilted board | Reuse the detection and the printed board; add a plane for each marker |
| Log ends | YOLO-World to find the stack, MobileSAM to outline the ends (`src/detector.py`, `src/log_outlines.py`) | Reuse for truck photos and for single cut faces |
| `models/best.pt` | Our trained YOLO11-seg. **It knows only `timber` (long sides) and `grapple`** | Keep for loading videos. It cannot outline a cut face, so SAM does |
| Rear photo count, loading video count, tag reader, Excel tally | Working and tested | Keep, as supporting evidence and not as the measurement |
| Truck loads ("consignments") | One photo per stack, checked marks, sign-off | Keep working, reachable from Dispatch |
| Photo matching | SIFT between two photos of the same stack (`src/photo_match.py`) | Its lessons are reused; TimberID compares single ends |
| Tests | 35 files, SQLite and optional Postgres, stub detectors | Extend. There were no tests of the screens |
| Real data here | 3 photos of the same 48 logs one second apart, 3 photos of other trucks, 1 yard photo with tags, 6 videos | Used for a first TimberID check. **No ground photo of a single log with a marker exists**, so measurement accuracy cannot be checked yet |

Technical debt noted and left alone, because it works and is not in the way: `src/rear_audit.py` (2,950 lines) and
`src/api.py` (1,500 lines) are large; the README had grown into a manual.

## Phases and when each is finished

| Phase | What is built | Finished when |
|---|---|---|
| 1 Ground measurement | Marker plane, cut-face outline, shape measures, capture checks, commercial rule, formula versions | Known shapes seen at an angle are measured right in tests; bad captures are refused with what to do |
| 2 TimberID | SIFT fingerprints, shortlist, geometric check, open-set answer | Real same-log pairs are told apart from other logs; logs that are not enrolled are refused |
| 3 Data and evaluation | Field study capture, dataset format, scoring scripts | One command scores a dataset and writes the errors, not only the averages |
| 4 Digital inventory | Tables, log life cycle, corrections with reasons, movements, history | Constraints stop double entries; interrupted registrations can be resumed |
| 5 Loading and dispatch | Sessions, truck photos, ground scans, reconciliation, manifests | A hidden log is never shown as seen; a log cannot be on two trucks |
| 6 Screens | Home, Scan, Inventory, Dispatch, review, offline queue | Every screen uses the real API and works at phone and desk width |
| 7 Advanced recognition | DINOv2, FAISS, SuperPoint, LightGlue | **Only if** the scoring shows the baseline is not enough (see below) |
| 8 Production review | Security, speed, backup and restore, deployment guide | Full test run, documents match the code |

### What would justify phase 7

- **A learned global embedding (DINOv2)**: when the right log is missing from the shortlist of 5 in more than 2% of field queries.
- **FAISS**: when the shortlist step takes more than 1 second for a log, expected somewhere above 20,000 enrolled ends.
- **SuperPoint with LightGlue**: when ground-to-truck matching on field photos accepts too few logs while the shortlist is right.
- **Training our own model**: not before there are several hundred logs photographed on different days.

## Rules that need a decision from the business

The app works with the default and marks its figures as provisional until `measurement.rule_confirmed` is set.

1. **Which diameter?** Default: the circle with the same area as the cut face, as the app has always used. Others that can be
   chosen: the narrowest width (minimum Feret), or what a tape round the log reads.
2. **Which end?** Default: the lower of the two ends.
3. **Bark:** the outline follows the edge of the cut face, bark included where there is bark. Is bark deducted?
4. **Rounding:** girth to the nearest whole centimetre, half up, length as typed. Is the length rounded down?

## Data migration

New tables are created beside the present `records` table the first time the app needs them. Existing loads and accounts
are not changed. To move from SQLite to Postgres, `scripts/copy_records.py` copies the old records and the new tables.
