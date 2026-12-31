# Pilot: 5 to 10 trucks before the study

The pilot finds out what breaks while it is still cheap to fix. It is **not** an accuracy test: the 30-load study (`docs/tape_measure_study.md`) is. Do not count pilot trucks as study loads, because settings will probably change after the pilot.

Two things have never been tried on the real site: the video counter on the **fixed bay camera** (so far only on handheld clips), and **one truck photographed at several stages** (so far only three nearly identical sample photos). The pilot tries both.

## The six questions

| # | Question | How the pilot answers it | If the answer is bad |
|---|---|---|---|
| 1 | Does the bay-camera count work on the real fixed camera? | Camera count against the hand count, set by set | Redraw the zone (`scripts/set_roi.py`), change the camera position, then re-run the saved clips with new settings |
| 2 | What is a set, and does loading wait for the photo? | Minutes per photo, and the operators' notes | Make sets larger, or give the photo to someone who is not loading |
| 3 | Is the reference board in the photo and readable? | "Reference board found in x of y photos" | Move the board, add a second one, or fix it to the truck |
| 4 | Can the photos of one truck be matched with each other? | "Photos matched in x of y pairs", and the *Show the new logs* picture | Keep the phone in the same spot, keep the board in every photo |
| 5 | Is the photo count right, and why not when it is wrong? | Draft count and checked count against the hand count, and the reason for each miss (hidden logs, glare, wet bark, blur) | Change how and where the photo is taken |
| 6 | Is hand counting workable and trustworthy? | On the first two trucks two people count separately and compare | Fix the counting routine before trusting any other number |

## Decide before the first truck

Write these three down and use them for every pilot truck. Change one only between trucks, and note when you did.

1. **What is a set?** One round of loading between two photos. Choose something the loader can recognise without counting, for example a fixed number of grapple lifts or one layer. Photos cost time, so sets that are too small slow loading, and sets that are too large make the camera-against-photo check coarse. Question 2 tells you if you chose well.
2. **Where does the board go?** The board must lie flat against the log ends in the plane the diameters are measured in. Try one way on some trucks and the other on others: a person holds it against the newest logs for each photo, or it is fixed to the truck. Write which on the sheet for every photo.
3. **Where does the phone stand?** A marked spot behind the truck, whole stack in the frame, landscape, no zoom. The same spot for every set of a truck makes matching easier.

## Setup (once)

- **Camera.** Mount it so the truck bed and the grapple's path over it are in view. Record every set to a file, so a clip can be run again after settings change; these clips are your test set for the video counter. Write down the mounting height, angle and distance. Mark the zone with `scripts/set_roi.py` on a frame from the real camera and put the printed lines in `config/settings.yaml`.
- **Camera position.** Three candidate positions are drawn in `docs/camera_angles/`, each with a plan of where the camera stands: [high, square to the truck](camera_angles/angle_1_high_side_on.png) (about 5.5 m up, 15 m back; the same angle as the sample clips but raised, because at ground level the side boards hide the logs in the bed), [high rear-quarter](camera_angles/angle_2_rear_quarter.png) (sees the log ends as round faces, but the loader stands behind the tail, so check the line of sight on site first and draw the trapezoid zone yourself), and [overhead](camera_angles/angle_3_overhead.png) (the grapple is always in view, but only the top layer of a bundle shows). The pictures are drawn scenes, and nothing has been compared on real footage yet. To choose, put a phone on a tripod at each position you can use and record all of them during the same sets; then score each camera's clips against the same hand counts (`scripts/score_video_counts.py`) and write the winner and the mounting height, angle and distance on the sheet.
- **Board.** Print with `scripts/make_reference_board.py`, mount it flat and rigid, measure the marker side, and set `rear_audit.reference_marker_cm`.
- **Server.** Start it (`uvicorn src.api:app`) and open the app once to see it works.
- Do not change settings between pilot trucks unless you note it on the sheet.

## For each truck

1. Make a folder `data/pilot/<plate>_<date>/` (it is not saved to git) and keep the files in it.
2. **During every set**, count the logs loaded by hand and write the number down. On the first two trucks two people count separately and compare afterwards.
3. Let the camera record the set to a file.
4. After the set, take the phone photo, two shots if you can, and keep the sharper one. Write on the sheet where the board was and how long the photo took. When a photo goes through the page, a red *Retake this photo* panel means it is blurry, too dark, cut off, or has no usable board: retake it while the truck is still there, and note on the sheet how often that happened. The limits are rough, so also note any photo the page passed that you think is poor.
5. Fill in `sheet.csv` (`python scripts/pilot_intake.py --template` prints the layout):

   ```
   set,hand_count,video_file,photo_file,note
   1,24,set1_video.mp4,set1_photo.jpg,board held on top layer; photo 1 min
   2,23,set2_video.mp4,set2_photo.jpg,loader waited about 2 min
   ```

6. Send it to the server:

   ```
   python scripts/pilot_intake.py data/pilot/TN01AB1234_20261220 --name "Your name" --party SAMPLE --grade K
   ```

   `--name` is your office account; the script asks for its password.

   This creates the truck as a load in the list of consignments, counts each set's video and photo, and prints the three counts side by side with the pilot checks (board found, photos matched, camera against hand). It writes `pilot_truth.csv` and `pilot_result.json` into the folder.
7. Open the truck on the page. For each photo look at the marks, fix them, and **Save this count**. Open *Show the new logs* on each set after the first and look at the picture: are the green logs really the new ones?
8. Score the truck: `python scripts/study_report.py --truth data/pilot/<truck>/pilot_truth.csv`.

When something goes wrong (a missing clip, a photo with the board hidden, a log nobody could count), write it in the note column and keep the truck in the pilot. The failures are the point.

## After the pilot

Answer the six questions in writing, with the truck and set numbers that show each answer, and decide what changes before the study:

| # | Answer | What changes before the study |
|---|---|---|
| 1 | | |
| 2 | | |
| 3 | | |
| 4 | | |
| 5 | | |
| 6 | | |

Start the study only when you have settled the definition of a set, the board position and the phone position, and the camera counts are no longer failing for a reason you can fix. Write down what "good enough" is for the study (the blank table in `docs/tape_measure_study.md`) before the first study load.
