# Implementation status

Updated 30 December 2026. A new session can continue from here.

Words used: **implemented** (the code is there), **tested** (automatic tests pass, on drawn photos and in a real browser),
**checked on real photos** (with which), **field validated** (compared in the yard with what is known to be true).

## Where it stands

| Phase | Implemented | Tested | Checked on real photos | Field validated |
|---|---|---|---|---|
| 0 Audit | yes | 680 passed, 6 skipped before any change | - | - |
| 1 Ground measurement | yes | yes | outlines only: 24 of 24 log ends found, 23 within 10% of rings checked by hand. **No size could be checked**: there is no photo of a log with the marker beside it | **no** |
| 2 TimberID | yes | yes | 3 photos of one truck taken within seconds: 68 of 68 right, none wrong, 0 of 33 strangers accepted | **no** |
| 3 Field study and scoring | yes | yes | the scoring ran on those 3 photos | waits for the study |
| 4 Digital inventory | yes | yes | - | **no** |
| 5 Loading and dispatch | yes | yes | one truck replayed from the same photos, so again an easy case: 10 of 10 logs recognised, none wrongly, in 94 s | **no** |
| 6 Screens | yes | 27 tests in Chrome or Edge, phone and desk size | - | **no** |
| 7 Heavier recognition models | no, on purpose | - | two alternatives compared, both worse: [docs/timberid.md](docs/timberid.md#would-a-neural-network-be-better) | - |
| 8 Production review | yes | yes | - | - |

**In one sentence:** everything is built and works on test photos; how exactly it measures, and whether it recognises logs days later, nobody knows
until about 100 logs have been measured with the app *and* the tape. How to do that is in [docs/field_study.md](docs/field_study.md).

## Test results

On 31 December 2026 (Postgres: 30 December, before the last changes to the photo count), Windows 11, Python 3.14, processor only:

| What | Result |
|---|---|
| Before any change (29 December) | 680 passed, 6 skipped |
| Everything except the browser, SQLite | 974 passed, 7 skipped, in 4:42 with three parts side by side |
| The screens in a real browser, phone and desk size | 28 passed |
| Database, yard, consignments and sign-in once more, on Postgres 17.12 | 303 passed, 1 skipped |

That is 1,009 tests. Six of the seven skipped ones need a Postgres and passed there; the other needs a photo that is not in git.

Counter-checks: the newest rules (releasing only what was shown, one answer for every photo of an end, a slow connection) were taken out again on purpose, and their tests failed as they should.

## Counting a truck from a photo

Compared on 31 December 2026 with the older `timber` repository, on 15 photos of one stack each, from 4 trucks. The true logs were marked by eye before either version ran.

| Of 593 clear log ends (some logs are in several photos) | Missed | Marks that are no log |
|---|---|---|
| Older version | 17 | 96 |
| This version | 6 | 7 |

It shows which one is better, not how good it is on a new truck: there are only 4 trucks, and some of these photos were used during development. Logs half hidden behind others are left out of the table.

Two faults found by it are put right: a nearer second stack was left out without a word (now the photo asks for one photo of each stack), and a photo without logs could give a count (now a picture like that is refused, or a person is asked). The counts of the 15 photos did not change.

## Not run anywhere yet

- Docker, because its engine does not answer on this computer. `docker-compose.yml` and `docker-compose.https.yml` are written and their names are checked by a test, no more.
- A graphics card. There is none here. All figures are from the processor.
- HTTPS with a real address. The settings for Caddy are written; the offline start of the page was tested on `localhost`.
- A phone in the yard. The screens were driven at phone size in a browser on the computer, with photos put where the camera would put them.

## Known limits

- **Hidden logs.** What no photo shows is never called recognised. It can be concluded from the ground, or confirmed by a person, and is listed and added up apart.
- **Concluding from the ground needs order:** one zone, a photo of everything left, and a count that agrees. After a truck whose rest was not photographed, or that
  named no zone, missing logs stay open. That is meant.
- **Blur.** At 2% of the width of an end, nothing is recognised any more. Dust on the lens is the likeliest reason.
- **The marker's distance.** One photo cannot show that the marker was held nearer than the wood. At 3 m each centimetre costs 0.3%.
- **Bark** is measured with the wood when it is inside the outline.
- **Length** is typed. One photo gives no reliable length.
- **Two stacks in one photo:** only one is counted. The photo says so when the nearer one shows five or more clear ends; with fewer it does not.
- **Side photos** are kept but recognise nothing.
- **Both ends of an unregistered log** count as two unknown ends when photos show both sides.
- **The question about two very different ends** comes at 30%. That is a starting value, not a measured one (`measurement.end_difference_pct`).
- **One copy of the app per database**, because each keeps the fingerprints in memory.
- **Plain `http`** is for the yard's own Wi-Fi only. The page opens without a connection only over HTTPS; photos already taken are kept on the phone either way.

## Decisions the business has to make

Until they are made, the app marks its figures as provisional. Set `measurement.basis`, `measurement.end` and then `measurement.rule_confirmed: true`.

1. **Which diameter counts?** Now: the circle with the same area as the cut end. Also possible: what a tape reads, or the narrowest width.
2. **Which end?** Now: the smaller one. Also possible: the average of both.
3. **Is bark deducted?** Now: no.
4. **Is the length rounded down?** Now: no, it counts as typed. The girth is rounded to the nearest centimetre, as in the team's own tally.

## What the production review found and changed

All of these were faults of the new code, found by reading it against the rules, shown by a failing test, and then corrected:

- A log end that the app missed in a photo of the ground looked like a log that had left. Now somebody counts what is left, and the photos must show as many.
- A log hidden on an earlier truck was given to the next one. Now any truck loaded since the log was last known to lie there keeps the question open.
- A stored photo from before the loading could count as "what is left". It is now pointed out and proves nothing.
- What a person said about an end became "recognised by its wood" on the next photo, a refused match came back, and one end could count as two. Now an answer belongs to the
  end, on every photo, and stays that person's word.
- A log seen on the ground after loading, or lying in the yard although a manifest has it, was not pointed out.
- Measuring a registered log again took a photo of any log. It now has to show that log, or a person says why.
- Two ends of very different size were registered without a question.
- An approved loading could show another list than its manifest. The whole assessment is now frozen with the approval.
- The office could release a list that had changed since it was on the screen. Now only what was shown can be approved; anything else is shown anew.
- A photo that was left out and added again failed. Approving a truck could bring a cancelled log back into stock.
- On a slow connection a person's own last change was taken for somebody else's, and after a real clash the screen went on showing the old figures.
- Comparing the photos of a truck held up everybody else's work for many seconds. It is now done before the database is touched.
- On a phone, the message about a problem could stand outside the visible part of the page. Every message now comes into view.
- Started without a window, the app left no trace of what failed. It now keeps a [server log](docs/deployment.md#when-something-is-wrong).
- On Postgres a truck could be read half before and half after somebody's change.

## Next steps

1. **The four decisions above.** They change the money, not the code.
2. **The field study** with about 100 logs and 3 trucks. Decide *before* looking at the results what is good enough.
3. **HTTPS** if phones should open the app in dead spots, and a daily backup: [docs/deployment.md](docs/deployment.md#backup-and-restore).
4. **Then** look at the limits again (`timberid.*`), at lens correction (`scripts/calibrate_camera.py`), and at phase 7 only if the study shows that the right log is missed.
   What would justify it is in [UPGRADE_PLAN.md](UPGRADE_PLAN.md#what-would-justify-phase-7).

Nothing has been committed or pushed: the owner decides when.
