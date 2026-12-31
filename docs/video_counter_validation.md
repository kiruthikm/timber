# Measuring the video counter honestly

The video counter has never been scored against a real count. The number we have (mask mAP50 0.856 on the validation frames) says how well the model outlines logs and grapples in a picture, not how many logs it counts in a clip, and it is flattered by the way the dataset was split. This page is how to get a real number from the clips we already have.

## Why the existing score is flattering

`python scripts/split_video_dataset.py --audit` shows it. The sample clips were filmed in three bursts (clips started within two minutes of each other show the same scene):

| Group | Clips |
|---|---|
| 1 | 131838, 131916 |
| 2 | 132318 |
| 3 | 132807, 132832, 132901 |

The dataset's own validation frames are from 131838 (its partner 131916 is in training) and from 132901 (its other frames and 132832 are in training). So every validation frame has a same-scene neighbour in training, and the score measures memory as much as skill.

The shipped `models/best.pt` was also trained on frames of five of the six clips. Any count it gets on them is a ceiling.

## 1. Write the truth sheet (about 15 minutes of watching)

`data/video_truth.csv` already lists the six clips with their length. Replace each clip's row with one row per lift of the grapple:

```
clip,lift,logs,at_sec,note
20261212_131838,1,6,12.5,
20261212_131838,2,5,24.0,one log went back on the pile - not counted
20261212_132807,,0,,nothing is loaded in this clip
```

- **A lift** is one time the grapple lets go of logs onto the truck. Logs it puts back on the pile, and logs already on the truck, are not counted.
- **`logs`** is how many logs it let go of in that lift. Pause the video and count; if a bundle is too tangled to count, write that in the note.
- **`at_sec`** is the time the video player shows when the grapple lets go. Give it for every lift of a clip, or for none. With times each lift is matched with the camera's and the error is split into its causes; without them only the clip total is scored.
- **A clip with no loading** gets one row with the lift empty and `logs` 0.
- **Count twice**, or have a second person count a clip. If two counts of the same clip differ, the camera cannot be expected to match either.
- The camera is handheld in these clips and pans. Count what you can see go on the truck and say in the note when the truck left the frame.

## 2. Score the shipped model (a ceiling, not an accuracy)

```
python scripts/score_video_counts.py --truth data/video_truth.csv
```

Close the browser and stop the demo server first: a video needs about 1.5 GB of memory. The script prints each clip's hand count against the camera's, the lifts matched one by one, and where the error comes from. It labels the run as in-sample.

## 3. Get the honest number (folds)

```
python scripts/split_video_dataset.py
```

builds three folds under `data/video_folds/`. In each, one whole recording group is held out of training. It prints, for every fold, the training command and the scoring command. Run them in order:

```
python scripts/train_yolo_seg.py --data data/video_folds/fold_1/data.yaml --model yolo11n-seg.pt --epochs 80 --imgsz 800 --batch 4 --device cpu --workers 0 --patience 25 --name fold_1 --output models/folds/fold_1.pt
python scripts/score_video_counts.py --truth data/video_truth.csv --weights models/folds/fold_1.pt --clips 131838 131916 --label fold_1
```

and the same for `fold_2` and `fold_3`, then

```
python scripts/score_video_counts.py --combine fold_1 fold_2 fold_3
```

pools the three held-out scores. Do not leave out `--output`: its default is `models/best.pt`, the shipped counter.

Each fold is a full training run. [Photo and video tools](photo_and_video_tools.md) gives about 70 seconds per epoch for this size on an 8 GB CPU, so a fold is up to 1.5 hours and the three together half a working day. Training on a GPU or Colab is much faster.

`fold_3` holds out only the portrait clips and trains on landscape clips only, so it also tests a different camera view. Report it on its own as well as pooled. The real fixed camera will also be a view the model has not seen, so this is the harder and fairer question.

## 4. Reading the result

The error of a clip is the sum of three causes, printed separately:

| Cause | What it means | Where to look |
|---|---|---|
| Wrong counts inside real lifts | The grapple's logs are over- or under-counted, for example several masks on one bundle | More labeled frames of bundles, the mask-overlap rules in `src/video_pipeline.py` |
| Lifts that were not there | A lift counted where the grapple only moved logs on the pile, or one lift counted twice | The zone (`scripts/set_roi.py`), `clear_hold_seconds`, camera panning |
| Lifts the camera missed | The grapple was not found, or left the zone without being seen empty | Frames of the missed lift added to the dataset |

## 5. What this does and does not tell us

- Six clips, about four and a half minutes, one site, one day, handheld: this is a rough guide and not an acceptance test.
- The folds measure how well the training recipe carries to unseen scenes. The model that ships is trained on everything, so it should do a little better, but there is no way to measure that on this data.
- Do not say a change improved the counter until the fold scores before and after it, on the same truth sheet, say so.
- The real answer comes from clips of the real fixed camera counted by hand the same way. Add them to the sheet as new rows.
