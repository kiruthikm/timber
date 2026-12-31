# Field study: how good is the app in our yard?

Nobody knows yet. The geometry was checked on drawn photos with known sizes and the recognition on photos taken a second apart. This study answers, with our own logs:

1. How far are the **diameter, length and CFT** from the tape?
2. How often is a log **recognised again** days later on a truck, and how often is it taken for another one?
3. Does the app say **unknown** when a log was never measured?
4. Is what it says is **on a truck** what was really on it?

Plan for about **100 logs** and 3 trucks. Fewer give a range too wide to decide anything: with 20 logs and no error, up to 16% wrong is still possible.
Everything below is in the app under *Field study* (*More* on a phone, *Tools* on a computer).

## What you need

- The marker, printed at 100% on A4 (*Marker to print*), glued to a stiff, matt board. Measure the black square; it must be 15.0 cm, or set `measurement.marker_cm`.
- A tape, a phone, and numbered **temporary labels**. Put them on the bark, not on the cut end. A yellow tag on the end is masked, anything else there would help the app and spoil the study.
- **Two people.** One uses the app. The other measures with the tape and does not see what the app says until everything is written down.

## Which logs

Take them as they come, not the pretty ones. Among the 100 there must be some that are muddy, split, painted, very thin, very thick, and several that look alike.
Keep every failure: a photo the app refused five times is a result.

## Day 1: on the ground, machines standing still

For each log:

1. *Measure new log*: end A, end B, length, register. Hold the marker flat beside the cut end, level with it, and stand about 3 metres away. Put the label number in *Tag*.
2. The second person measures **the girth at both ends** and the length with the tape, and enters them under *Field study*, *A registered log*.

Also photograph **20 logs that are not registered**, with a label such as X1, under *A log that is not registered*.

## Later: the same logs again

Photograph the ends again under *Field study*. Change one thing at a time and note it in the boxes: another day, another phone, 1 to 12 metres, sun, shade, dusk, wet, dried, dusty, from the side. Two or three photos per log are enough.
Never on a log that hangs, lies loose on a pile, or near a machine that is moving.

## Three trucks

1. Before loading, bring at least 15 study logs into one zone, and record them there.
2. Load as always.
3. Photograph the back, front and sides of the truck under *Field study* with *Where it lies: On a truck* and a name for the truck in *Truck, if it is on one*. Then what is left in the zone, with *Left on the ground after loading* and the same name.
4. The second person writes down **which labels went on the truck**.

## Score it

```bash
python scripts/field_study.py export data/private/study-1
```

This writes the photos and three tables. Fill in `trucks.csv` by hand, one line for each log that lay in the zone: `truck,log,loaded` with `yes` or `no`. Then:

```bash
python scripts/field_study.py score data/private/study-1
```

`data/private/study-1/report/report.md` lists the failures first, with pictures. Shares come with their 95% range. Errors are given log by log, because over a truck too large and too small cancel out and look better than they are.
The limits are judged on logs that had no part in setting them.

`--parts measurement timberid sides altered trucks` scores only some of it. The folder holds customers' logs and stays in `data/private`, which is not in git.

### The tables, if you make them by hand

| File | One row for | Columns that matter |
|---|---|---|
| `logs.csv` | each log | `log`, `girth_a_cm`, `girth_b_cm`, `length_m`, and `minutes` it took to register |
| `photos.csv` | each cut end in a photo | `file`, `log`, `end` (A, B, side), `role` (`reference` is what the app knows the log by, `query` is looked up), `x`, `y` a point on the end; `place`, `light`, `state`, `distance_m`, `slant_deg`, `group` (the truck), `device`, `taken_at` |
| `trucks.csv` | each log that lay in the zone | `truck`, `log`, `loaded` (yes or no) |

A log with no `reference` row was never registered, so *unknown* is the right answer for it. With `diameter_px` the end is taken as that ring; without it, the app outlines it.

## When is it good enough?

Decide this **before** looking at the results, and write it here. A proposal:

| Question | Good enough to rely on |
|---|---|
| Diameter against the tape | Average error under 2%, none over 6% among accepted photos |
| CFT of 20 logs together | Under 3% off, and not always to the same side |
| A log taken for another one | None in at least 300 photos |
| Recognised again on a truck, among ends that can be seen | At least 80%; the rest goes to a person |
| Photos refused on the ground | Under 1 in 5 |
| Time to register a log | Under 3 minutes for two people |

If the diameters are off to one side, look first at how the marker is held and at bark, then at `scripts/calibrate_camera.py`. If logs are not recognised, look at the pictures of the failures: focus and outline come first, the limits last.
