# Demo video plan (S2-15)

Script of the demo video that will be recorded in **F-16** with
`scripts/demo.py`. It follows the evaluation protocol of S2-11 (pull request
for #12, section "Protocol" of `splits/README.md`). Nothing here has been
recorded yet; every value shown as `…` comes from the final run.

| Item | Choice |
|---|---|
| Goal | show one verification system making three decisions: a correct accept, a correct reject and an error |
| Model | our CO3Net trained on the Tongji **train** split, seed 42 (CCNet can replace it, same script) |
| Data | Tongji **test** split only; never 11K Hands (`data/README.md`), never a palm of a member or classmate |
| Threshold | the FAR = 1e-4 threshold chosen on the Tongji **val** split, fixed before the demo |
| Length | about 3 minutes (to be checked against the limit in the final-project brief) |
| Recorded and edited by | M2 Khoa (F-16); reviewed by M1 |

## 1. Storyboard

| # | Time | On screen | Said |
|---|---|---|---|
| 1 | 0:00–0:20 | Title, course, group, paper citation; line "Public research dataset. All palm images are pixelated." | What the system does: decides whether two palm images come from the same palm |
| 2 | 0:20–0:45 | Pipeline diagram: ROI → network → 2,048-d vector → `arccos(cos)/π` → compare with threshold | Lower distance = more similar; test people were never seen in training |
| 3 | 0:45–1:05 | Terminal: the demo command starts; model, seed, threshold and its source (`scores_val.npz`) are printed | The threshold was chosen on the validation people, not on the people shown here |
| 4 | 1:05–1:30 | **Genuine pair**: enrolled image and probe (pixelated), distance `…`, threshold `…`, decision | Same palm, two sessions; distance below the threshold → accept |
| 5 | 1:30–1:55 | **Impostor pair**: same enrolled image, probe of another person | Different person; distance above the threshold → reject |
| 6 | 1:55–2:30 | **Failure case**: pair, distance, threshold, wrong decision in red, true label | Which error it is (false accept or false reject), how it was chosen, probable cause stated as a hypothesis |
| 7 | 2:30–2:50 | Genuine / impostor histograms of the test split with the threshold and the three pairs marked | The failure lies in the overlap of the two distributions; how rare it is: FAR `…`, FRR `…` with confidence interval |
| 8 | 2:50–3:00 | Link to the repository, limitations | Results hold for this dataset; no liveness detection |

Each pair screen shows the same five fields: neutral label ("Palm A, session
1"), distance, threshold, decision (ACCEPT / REJECT), truth (genuine /
impostor). File names and palm ids are not shown (section 3).

## 2. How the samples are chosen

The rules are fixed now, before any model exists, so that nobody can pick
pairs that look good.

### Genuine and impostor pairs

Drawn at random from `splits/tongji/test.txt` with seed 42, without looking at
scores. The impostor is a different **person**, not the other hand of the same
one. Run from the repository root:

```python
import random

rows = [line.split() for line in open("splits/tongji/test.txt")]
subject = {palm: subj for _, palm, subj in rows}
palms = sorted(subject)
images = {(p, s): sorted(path for path, palm, _ in rows if palm == p and path.startswith(s))
          for p in palms for s in ("session1", "session2")}

rng = random.Random(42)
for draw in range(1, 4):
    a = palms[int(rng.random() * len(palms))]
    others = [p for p in palms if subject[p] != subject[a]]
    b = others[int(rng.random() * len(others))]
    enrolled = images[a, "session1"][int(rng.random() * 10)]
    genuine = images[a, "session2"][int(rng.random() * 10)]
    impostor = images[b, "session2"][int(rng.random() * 10)]
    print(draw, a, b, enrolled, genuine, impostor)
```

| Draw | Palm A | Palm B | Enrolled (A, session 1) | Genuine probe (A, session 2) | Impostor probe (B, session 2) |
|---|---|---|---|---|---|
| **1 (used)** | 348 | 022 | `session1/03483.bmp` | `session2/03483.bmp` | `session2/00228.bmp` |
| 2 (reserve) | 361 | 531 | `session1/03611.bmp` | `session2/03615.bmp` | `session2/05311.bmp` |
| 3 (reserve) | 098 | 251 | `session1/00981.bmp` | `session2/00982.bmp` | `session2/02517.bmp` |

If the system decides one of the pairs of draw 1 wrongly, the whole draw is
replaced by the next one, and the video says so.

### Failure case

Chosen from **all** test comparisons (12,000 genuine, 1,428,000 impostor) at
the same threshold, in this order:

1. **False accept**: the impostor pair with the **smallest** distance, if that
   distance is at or below the threshold. This is the most serious error for
   an access-control system. It very probably exists: if the FAR on test
   equals its target, about 143 impostor pairs are accepted.
2. Otherwise **false reject**: the genuine pair with the **largest** distance, if
   it is above the threshold.
3. Otherwise CO3Net makes no error at this threshold: show the failure of the
   Fusion Code baseline, chosen by rules 1–2 with its own val threshold, and
   say that it is the baseline.

Ties are broken by the alphabetical order of (enrolled path, probe path). If
the pair of rule 1 is the two hands of one person, it is kept and this is
said. The file names are recorded in `results/` with the scores, not in the
video.

## 3. Privacy

The whole 128 × 128 ROI is biometric data, so the whole image is hidden, not a
part of it.

* **Method: pixelation.** The ROI is averaged over 16 × 16-pixel blocks (8 × 8
  values remain of 128 × 128) and enlarged with nearest-neighbour
  interpolation. Pixelation is preferred to a Gaussian blur because averaging
  over blocks discards the detail, while a blur with a known kernel can be
  partly inverted.
* **When:** in memory, inside `scripts/demo.py`, before anything is drawn or
  written. The network receives the original ROI; the screen never does. The
  blurring is not done in the video editor, so no clear frame is ever recorded.
* **Check before recording (F-16), on the val split:** replace every probe by
  its pixelated version and match it with the original enrolled images. The TAR
  at the demo threshold must be ≤ 1 %. If it is higher, use 32 × 32 blocks
  and repeat. The 1 % limit is our own choice. The strength has **not** been
  tested on images yet.
* **What it does not guarantee:** the dataset is public, so someone who has it
  could pixelate all its images and search for the closest one. For this
  reason the video shows no file name, palm id or subject id, and three pairs
  at most.
* **Data rules:** only the public dataset, downloaded by the person who records
  from the official page. The Tongji page states no license; we use it for
  course work only and cite its paper (`data/README.md`). No palm of a member,
  classmate or other person without written consent, not even as a joke shot.
* **Files:** frames and raw recordings stay in `demo_outputs/` (git-ignored).
  Only the finished video leaves the machine, after the check below.
* The desktop is prepared before recording: no open image viewer, file manager
  with thumbnails, notification, token or e-mail visible.

## 4. Requirements for `scripts/demo.py` (F-07 / F-16)

The command planned in the README stays valid; two options are proposed:

```bash
python scripts/demo.py --config configs/co3net_tongji.yaml --checkpoint <path> \
    --threshold-from <run>/scores_val.npz --case genuine|impostor|failure
```

* `--threshold-from` computes the threshold with `metrics.threshold_at_far`
  (FAR = 1e-4), as `scripts/evaluate.py` does. No threshold is typed by hand.
* Distances shown are computed live by `palmrec.matching`, and must equal the
  values in `scores_test.npz` for the same pair.
* A unit test checks the pixelation on a synthetic image: every 16 × 16 block
  of the output is constant.

## 5. Tools and steps

| Step | Tool | Output |
|---|---|---|
| Run the three cases | `scripts/demo.py` | pixelated screens, `demo_outputs/` |
| Record screen and voice | OBS Studio, 1920 × 1080 | raw recording, `demo_outputs/` |
| Cut, titles, subtitles | Shotcut | final `.mp4` |
| Second person watches the whole video | M1 | go / no-go |

Check before publishing:

- [ ] no clear palm image in any frame, including transitions and terminal output
- [ ] no file name, palm id, subject id, token or personal data visible
- [ ] genuine, impostor and failure cases all shown with distance, threshold and decision
- [ ] threshold and numbers equal those of the final report
- [ ] dataset and paper cited

If the trained model is not ready in time, the same script and rules are used
with the Fusion Code baseline (F-08), which needs no GPU.

## 6. Seminar 2 requirements covered

| Requirement (Seminar 2 brief, §3, part 4) | Section |
|---|---|
| Steps that will be recorded | 1 |
| Genuine, impostor and wrong-decision samples | 2 |
| How the biometric data is blurred | 3 |
