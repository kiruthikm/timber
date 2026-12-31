# Architecture

One FastAPI process, one database, a folder of photos, and screens in plain JavaScript. It runs on an ordinary office
PC without a graphics card and without internet. What is finished and proven is in
[IMPLEMENTATION_STATUS.md](IMPLEMENTATION_STATUS.md); why things were built in this order is in [UPGRADE_PLAN.md](UPGRADE_PLAN.md).

## The idea

*Measure once. Identify naturally. Verify independently.*

1. A log is **measured** while it lies still on the ground: a photo of each cut end with a printed marker beside it, and
   the length by tape. These figures are the ones it is sold by. Nothing later changes them except a correction with a reason.
2. The same two photos give its **fingerprints**. TimberID recognises the log later by its own wood, so no tag is needed.
3. Loading goes on as it always did. Afterwards the truck is photographed, and what is left on the ground if that is
   practical, and the app **works out** which logs are on the truck, always saying how it knows.

Three rules shape the code:

- What was seen, what a person said and what was only concluded are kept apart, from the database to the Excel file.
- A log that cannot be recognised stays unknown. The nearest log is never taken because it is the nearest.
- Originals are kept, and nothing is overwritten: a change is a new row with a name, a time and a reason.

## The parts

```text
phone or PC browser                      src/static/phone/   (no build step)
  outbox.js   photos wait here until the computer has answered
      |  HTTP on the yard's Wi-Fi, or HTTPS
FastAPI       src/api.py  +  src/login.py (sign-in, roles)  +  src/yard/api.py (/yard/...)
      |
  Inventory  (logs, both ends, corrections, stock)      Dispatch  (trucks, photos, decisions, approval)
      |   \________________ TimberID, Gallery ________________/        |
      |                                                          reconcile  (rules only)
  Jobs: 2 workers -- read_end (one cut end)  /  find_ends (a truck photo) -- TimberDetector (YOLO-World, MobileSAM)
      |
SQLite file or Postgres  (src/storage.py)      data/outputs/yard/  (photos as received, pictures, previews)
```

### `src/yard`: measuring, recognising, stock and trucks

| Module | Its one job |
|---|---|
| `calibration.py` | From photo pixels to centimetres by the marker's plane; what makes a marker unusable; lens bend |
| `face.py` | The outline of one cut end (SAM) and its shape: area, girth as a tape reads it, narrowest and widest width |
| `closeup.py` | The end as a standard picture of 360 x 360, and the checks on focus and light |
| `measure.py` | One photo in, one reading out: outline, sizes, error, and every reason to take the photo again |
| `commercial.py` | Which diameter counts, and the CFT. Every formula has a name with a version |
| `timberid.py`, `gallery.py` | Fingerprint, comparison, the decision; finding the few likely logs among thousands |
| `database.py`, `transfer.py` | Tables, their versions, the helpers to read and write them; moving them to another database |
| `photos.py` | Photos as received, under their checksum; pictures cut out of them; small copies for the screen |
| `jobs.py` | Slow work in the background, kept in the database so that a power cut loses nothing |
| `inventory.py` | A log from its first photo to a correction years later |
| `ends.py`, `dispatch.py` | The log ends in a photo of many; a truck from the first log to the manifest |
| `reconcile.py` | What went on a truck. No photos and no database, so every rule can be tested in a line |
| `reports.py`, `views.py`, `api.py`, `errors.py`, `app.py` | Exports, answer shapes, addresses, refusals, and putting it together |
| `study.py`, `evaluation.py`, `altered.py` | The field study, and scoring the app on photos with known answers |

New beside it is `src/server_log.py`: what the app did and what failed, as lines of JSON in a file that stays small ([how to read it](docs/deployment.md#when-something-is-wrong)).

### What was there before, and is used

| Part | Used for |
|---|---|
| `detector.py`, `sam_decoder.py`, `log_outlines.py`, `rear_audit.py` | Finding the log ends in truck photos. `reference_board.py` finds the markers |
| `storage.py`, `accounts.py`, `login.py`, `upload_limits.py` | Database, people, sign-in, refusing uploads that are too large |
| `export_xlsx.py`, `volume.py` | The team's own tally sheet and its Hoppus figures |
| Consignments by photo, loading video, live camera, tag reader | Still work as they did; see [docs/photo_and_video_tools.md](docs/photo_and_video_tools.md) |

## How an end is measured

1. `detect_markers` finds the printed square; its corners give a plane (`MarkerPlane`). With a lens file, the bend is taken out first.
2. SAM is asked at likely places, or where the person tapped, for the outline. It follows the wood as it is; no circle is fitted.
3. The outline is moved into the marker's plane and measured there, so standing a little to the side does no harm.
4. The marker may be held crooked, which no picture of the marker shows. The size is therefore also worked out as if only
   the marker were slanted. If the two differ by more than 5% and the face is not clearly rounder in the marker's plane, the
   photo is refused.
5. Every reason to refuse says what to do. A person can tap, draw the outline, or type a tape girth with a reason.
6. The wood is checked as well: the photo of end B must not show end A, a log that looks registered already is pointed out,
   and measuring a registered log again needs a photo of that log. Ends that differ by more than 30% are asked about.

What one photo can never show is a marker held nearer to the camera than the wood. At 3 m each centimetre costs 0.3%, at
1 m it costs 1%. The app says so when the phone was close.

## How a log is recognised

SIFT spots on the evened-out standard picture, a shortlist by voting, then a close comparison: spots must match both ways and
lie the same way on both faces (turned, larger or smaller, but in one piece). The number of agreeing places decides, with a lead
over the second-best log and a spread over the face. The answers are *accepted*, *ambiguous*, *review*, *unknown*,
*insufficient* and *low quality*. Limits, measurements and weak spots are in [docs/timberid.md](docs/timberid.md).

## How a truck is worked out

`reconcile.py` turns the evidence into one line per log:

| Standing | Needs |
|---|---|
| **verified** | The wood was recognised in a photo of this truck, without help |
| **confirmed** | A person said so, for the log or for one face in a photo, with a reason |
| **inferred** | All of these: the truck loaded from one recorded zone; no other truck was loaded there, or without naming a zone, since this log was last known to lie in it; after loading somebody photographed and counted what was left; the photos show that many logs, and each could be read; this one is not among them |
| **unresolved** | Anything else, with the reason |

Verified and confirmed logs make the *confirmed CFT*, inferred ones the *provisional CFT*. They are never added up without
saying so. A log is moved from one standing to another by evidence alone: take a photo back and it falls back.

- **An answer is about a cut end, not about a photo.** The photos of one truck are compared with each other, and faces that
  show the same end stand and fall together. What a person said stays that person's word on every photo of it. If the wood
  later names a log the person was not shown, they are asked again.
- **The count guards against what the app does not see.** An end that is missed in a photo of the ground would look like a
  log that has left. So somebody counts the logs there, and as long as the photos show another number, nothing is inferred.
- **The last truck does not get what an earlier one may have taken.** Photographing the ground after each truck keeps the
  next one certain.
- **The ground has the last word.** A log seen there after loading is taken off the truck. One that is on a manifest and
  is seen in the yard is pointed out under *To check*.

Approval needs the office, a reason when anything is open, and freezes a manifest. **What is approved is what was on the
screen.** If a photo, an answer or a length has changed the list, the volumes or the open questions since then, the approval
is refused and the truck is shown anew. Reopening makes the manifest void and keeps it; the next approval gets the next number.

## Data

The yard has 21 tables beside the older `records` table (loads and accounts). They are described in `MIGRATIONS` in
`src/yard/database.py`. The database itself refuses what must never happen:

| Must never happen | Refused by |
|---|---|
| Two logs with one number, or one tag on two logs | unique `code`, unique `tag` |
| Two current measurements of one end | unique index on `(log_id, log_end)` where accepted |
| Two open loadings of one truck | unique index on `truck_id` where open or held |
| One log dispatched twice | unique index on `log_id` over active manifest lines |
| The same photo counted twice | unique checksum; unique photo in a scan |
| A request repeated by a bad connection counting twice | unique `client_key` |
| Stock without a volume | check on `status` |

**A log's states:** `incomplete`, `available`, `allocated`, `loading_observed`, `loaded_inferred`, `verified`, `review`,
`dispatched`, `delivered`, `void`. While a truck is being loaded they follow its evidence; nobody sets them by hand.

**Versions.** A reading keeps `end/1`, a fingerprint `sift-360/1`, a volume `hoppus-whole-girth/1` and its rule. An old log
keeps the figures it was registered with. Fingerprints of an older kind are made again from the kept pictures at start.

**Changing the tables.** Add a step at the end of `MIGRATIONS`; never edit an earlier one. It is applied once, at the first
use after the update. A database newer than the app is refused.

**Files.** `data/outputs/yard/photos/<first two letters>/<checksum>.jpg` is the photo as the phone sent it. `pictures/` holds
the standard pictures (the fingerprints can be rebuilt from them), `previews/` can be deleted at any time.

## Web addresses

`/docs` on the running app lists all of them. The rules they share:

- Whatever creates something carries a `client_key` made by the phone. Sending it again gives the same answer.
- A photo is answered at once with the state `waiting`, and read in the background. The screen asks until it changes.
- A refusal is `{"detail": "words for the person", "code": "word for the screen"}`: 422 not possible, 404 not there, 409 changed meanwhile or in the way of something else.
- Changing a log and approving a loading send back the `version` that was shown. If it is no longer the present one, nothing happens and the answer is 409.
- Everything needs a sign-in. Releasing, reopening and delivering a truck, reports and closing a zone need an office account.

## Screens

Four places: Home, Scan, Inventory, Dispatch. `yard.js` holds the shared parts, home, scan and inventory; `measure.js` the
measuring steps; `dispatch.js` trucks, ground scans and the review of a doubtful end; `study.js` the field study.
`outbox.js` writes each photo into the phone's own database the moment it is taken and removes it only after the computer has
answered. `sw.js` lets the page open in a dead spot; browsers allow that on HTTPS only.

## Decisions

| Decision | Why | Look at it again when |
|---|---|---|
| One process, no message queue, no container needed | One yard, one PC, few people at a time. Jobs in the database survive a restart | Several yards share a server |
| SQLite by default, Postgres by a setting | Nothing to install; one file to back up | More than one copy of the app has to write |
| SIFT instead of a neural network | On our photos it found every log, and general-purpose networks ranked the right log worse ([figures](docs/timberid.md)). It needs no graphics card and shows which points agree | Field photos fail while the outline is right |
| No FAISS | A plain search of 4,000 ends takes 0.9 s | A shortlist takes over 1 s, about 20,000 ends |
| SAM for the outline, not `models/best.pt` | Our trained model knows long sides and the grapple, not cut ends | There are outlined field photos to train on |
| Length by hand | One photo gives no reliable length | A tested method exists |
| Diameter, length and species never decide an identity | Many logs have the same size | Never |

One copy of the app per database. Two copies would each keep their own fingerprints in memory and would not see the other's new logs until restarted.
