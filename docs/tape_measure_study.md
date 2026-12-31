# Tape-measure study: how to run it

This study finds out how far off the system is, on real loads, against what a person counts and measures by hand. It answers three questions:

1. How many logs do the **bay camera** and the **phone photo** get wrong, set by set?
2. Does comparing the two counts (the cross-check) catch the errors, or do both go wrong together?
3. How far is the **cft** from the tape volume, and what correction factor and error range should go in `config/settings.yaml`?

Plan for **30 loads**. Ten is enough for a first rough factor and range; the numbers are not reliable below that.

## What you need

- The demo server running, with the bay camera counting each set (the **Loading video** page can put its result into a set, or you can type the camera's count).
- A printed reference board (`python scripts/make_reference_board.py`), with its marker side measured and set as `rear_audit.reference_marker_cm`. Without a board or a fixed-camera scale the cft cannot be compared.
- A tally sheet per load, a tape measure, a phone.
- Two people if possible: one loads and photographs, one counts by hand.

## Choosing the loads

Take the loads as they come. Do not pick easy ones. Write down species, log length, light (sun, shade, rain) and anything unusual. If a photo fails or the camera misses a set, keep that load in the study and note it: failures are part of the answer.

## For each load

1. Start the load with `POST /loads` (the server's `/docs` page has a form for it) with the plate, party and grade; its photos then each show *the whole stack so far*. Open it from the list of consignments and add a set for each round. Write the load id on the tally sheet.
2. **During every set**, count the logs loaded in that set by hand and write the number down. Do this *before* looking at the screen, and never change it afterwards.
3. Enter the bay camera's count for the set.
4. After the set, take the phone photo from behind the truck with the board held flat against the log ends and the whole stack in frame, and upload it to that set. Do not move logs for the photo.
5. Look at the photo's count, fix any wrong marks, and **Save this count**. The automatic count (the draft) stays on file, so the study can compare it with the checked one. Do not upload a photo again under the same session id.
6. When loading is finished, measure the whole load with the tape by the rule the buyer pays on (use the same rule every time) and write down the cft. Count the logs on the finished truck.
7. Optional but useful: tape-measure the end diameter of every log of a load, or of at least 15 spread across the stack. This separates a wrong scale from taper and bark.

## Rules that keep the study honest

- Hand tallies are written before the system's numbers are seen and are never edited.
- Do not change `config/settings.yaml` (tolerances, scale, correction) while the study runs. A setting changed halfway makes the loads incomparable.
- Record every load, including ones that went wrong.
- Use one tape rule for all 30 loads.

## Entering the data

Make a CSV (`python scripts/study_report.py --template` prints an example):

```
load_id,set,true_logs,tape_cft,note
TN-01-AB-1234_20261219_ab12,1,24,,counted by hand
TN-01-AB-1234_20261219_ab12,2,23,,
TN-01-AB-1234_20261219_ab12,,47,1210.5,whole load: logs on the truck and the tape volume
```

A row with a set number is the logs loaded in that set. A row with no set number is the whole load. If you measured diameters, add a second file with the columns `load_id,diameter_cm`, one row per log.

Then run:

```
python scripts/study_report.py --truth study_truth.csv [--diameters study_diameters.csv] [--json result.json]
```

## Reading the report

- **Counts against the hand tally**: the camera per set, the photo as drawn, the photo after a person checked it, and the finished load. The gap between *draft* and *checked* is how much the person has to fix.
- **New logs of each set**: the count the page shows, found by matching the photos or by subtracting counts, against the hand tally.
- **Cross-check**: the important block. *Agreed, but at least one was wrong* is the case the check cannot see (both undercount the same way). *Flagged; the camera/photo was right* shows which side to trust.
- **cft**: the system against the tape, and the correction factor and error range to paste into `config/settings.yaml`. A load whose photo count differs from the hand tally is shown but left out of the fit, so the factor corrects taper and bark and does not absorb missing logs.
- **Hand-checked photos saved as training data**: photos where every log was outlined. These are what a later retraining of the detector would use.

## Decide first what is good enough

Before the first load, write down the numbers you will accept. For example: the share of sets within tolerance, the typical miss in logs, the cft error range you can live with. The report then answers "yes" or "no" instead of "it looks fine". Leave the numbers blank until you have chosen them.

| Measure | Accept if |
|---|---|
| Sets where the camera is within tolerance of the tally | |
| Sets where the photo (checked) is within tolerance | |
| Errors the cross-check cannot see (both wrong, agreeing) | |
| cft error range (9 loads in 10 within) | |

## After the 30 loads

1. Paste the correction factor and error range into `config/settings.yaml` and restart the server.
2. Look at the loads with large errors one by one. Usually it is a wrong count, a wrong scale (board not flat, or not in the picture) or an unusual species.
3. Retraining the detector comes last, after these numbers are in. Retraining on this computer (CPU only, about 8 GB of memory) is slow, so decide how many outlined photos are enough before starting.
