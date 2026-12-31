# TimberID: recognising a log by its wood

Rings, cracks, knots and saw marks make every cut end different. TimberID finds up to 700 small spots on an end, looks for them
on the ends it knows, and counts how many agree. That count is evidence. It is **not a probability**, and the app never shows a percentage for a match.

> **What this proves so far.** Logs were recognised again on photos of the same truck taken about a second apart, and on such
> photos made harder by a computer. That is an easy case. Nobody has yet photographed logs on the ground and again on a truck
> days later. Until the [field study](field_study.md) is done, treat every answer as a proposal.

## Step by step

1. **Outline** the end (SAM), or take the outline a person drew.
2. **Standard picture:** 360 x 360 pixels, the end filling 92% of it, everything outside masked, contrast evened. With a
   marker in the photo a slanted end is turned to face the camera. Printed yellow tags are masked: a tag can be moved to another log.
3. **Spots:** SIFT, the strongest 700, stored as RootSIFT in 95 KB per end.
4. **Shortlist:** 200 spots of the new end vote for the known ends that have the nearest spots. The best 5 logs go on.
5. **Close comparison:** a spot counts when its partner is clearly nearer than the next best, also the other way round, and when
   all of them together lie the same way on both ends (one turn, one scale, one shift, within 7 pixels). Spots closer than 4 pixels count once.
6. **Decision:**

| Answer | When |
|---|---|
| Accepted match | At least 25 points, spread over at least 12% of the face, and twice as many as the next best **log** |
| Ambiguous match | Enough points, but another log has more than half as many |
| Manual review required | 12 to 24 points, or all of them in one small part of the face |
| Unknown log | Fewer than 12 points on a good photo |
| Insufficient matching evidence | Fewer than 12 points, and the face shows fewer than 120 spots |
| Insufficient image quality | Fewer than 12 points on a photo that is too small, dark or blurred |

The two ends of a log are two fingerprints of one number. In one photo a log counts once; if two faces match one log, the weaker is left open.
A log measured a second time is noticed before it is registered, and measuring a registered log again needs a photo of that log.
The photos of one truck are also compared with each other: an end that is on two of them counts once, and one answer of a person holds for both.

The limits are `timberid.*` in `config/settings.yaml`. Diameter and length play no part in the decision.

## What was measured

Computer: Intel i5-8500T, 8 GB, no graphics card. Real photos, customers' data, not in git.

### The same logs on another photo (29 December 2026)

Three photos of one truck, one after the other within about two seconds, rings checked by hand. The first is what the logs are
known by. 93 ends enrolled, some from other trucks. The limits were set on part of the logs; these are the results on the 34 others.

| | Result | 95% range |
|---|---|---|
| Accepted, and right | 68 of 68 | 95 to 100% |
| Accepted, but wrong | 0 of 68 | 0 to 5% |
| Logs that are not enrolled, accepted as one that is | 0 of 33 | 0 to 10% |
| The same with each enrolled log left out once | 0 of 68 | 0 to 5% |

Points for the right log: lowest 30, middle 160. For the best wrong log: middle 2, **highest 18**. Over 4,727 pairs of different logs
in an earlier check the highest was 10.

**The 18 points were not chance.** The ring of one end reached a little over its neighbour, and that strip of neighbouring wood matched the
neighbour. This is why a match must be spread over the face (those 18 covered 3%), and why a good outline matters more than a clever model.

### The same photos made harder by a computer

24 ends for each line. Mud drawn by a computer is not mud: this shows where recognition gives way, not how good it is in the yard.

| Change | Right | To a person | Unknown or refused | Wrong |
|---|---|---|---|---|
| Turned upside down; 120, 90 or 70 pixels wide; 25° from the side; half hidden; dark; bright; hard shadow; 30% mud; poor outline | 24 each | 0 | 0 | 0 |
| 40° from the side | 23 | 1 | 0 | 0 |
| Blurred by 1% of its width | 23 | 1 | 0 | 0 |
| 60% under mud | 23 | 1 | 0 | 0 |
| Small, slanted, turned, shadow and mud together | 23 | 1 | 0 | 0 |
| 70% hidden | 13 | 6 | 5 | 0 |
| Blurred by 2% of its width | 0 | 9 | 15 | 0 |

Blur is the enemy. In the yard, wiping the lens and tapping to focus is worth more than anything in this file.

### One truck on two photos (30 December 2026)

Two of those photos, with no log registered, so that only the photos could be compared with each other. All 48 ends of the first were found again on
the second, each where it belongs: every one had moved by the same 101 pixels, give or take 11. The app counted 48 logs, not 96. Comparing took 4 seconds.

### Speed

42 ms to look one end up among 93. The shortlist takes about 40 ms there, and 0.9 s among 4,000 made-up ends, using 61 MB. Outlining and
reading one close-up takes about 5 s, a truck photo with 48 logs about 40 s to two minutes, both in the background.

## Would a neural network be better?

Asked on 138 ends of three trucks with 48 queries. "Harder" is turned by 70°, darker and 120 pixels wide. *Top 5* is how often the right log was among the first five.

| | Top 1 | Top 5 | Top 1, harder | Top 5, harder | Time per end |
|---|---|---|---|---|---|
| **SIFT, as used** | 100% | 100% | 100% | 100% | about 75 ms |
| MobileSAM's image encoder | 21% | 31% | 6% | 29% | about 110 ms |
| Small picture and colours | 98% | 100% | 21% | 56% | under 5 ms |

A general-purpose network looks at what a thing is, and these are all cut logs. DINOv2, SuperPoint with LightGlue and a network trained on our own
logs were **not** tried. They need downloads, more memory and, for training, hundreds of logs photographed on different days. The plan says what
would justify them ([UPGRADE_PLAN.md](../UPGRADE_PLAN.md)); nothing measured so far does.

## What is known not to work, or not known

- **Inner logs.** An end that no photo shows cannot be recognised. It can be inferred from the ground or confirmed by a person, and is shown as that.
- **A fresh cut.** Trimming an end removes its fingerprint. The other end still works. *Measure end A again* on the log's page: the app says that the wood looks different,
  a person confirms which log it is and why, and the log is known by its new end from then on. Its length has to be changed too.
- **Drying, rain, weeks in the sun, paint.** Not tested. This is the main question of the field study.
- **Side of the log.** Side photos can be kept with a log, but nothing is recognised by them: there are no photos to test it with.
- **Two logs sawn from one trunk.** The facing ends are mirror images of nearly the same wood. SIFT does not match mirror images, but this was not tested on real logs.

## Changing a limit

1. Score the present limits: `python scripts/field_study.py score data/private/study-1 --parts timberid altered`.
2. The report names the highest number of points any wrong log had on the tuning logs, and what a limit there would give on the *other* logs.
3. Change `timberid.accept_points` only when that holds on several hundred photos of logs photographed on different days. Too low gives a log the
   name of another. Too high only gives a person more to look at.

When the way fingerprints are made changes, give `EXTRACTOR` in `src/yard/timberid.py` a new name. The app then makes all of them again at its next start.
