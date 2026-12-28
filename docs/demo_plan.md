# Demo video plan (S2-15)

Script of the demo video that will be recorded in **F-16** with
`scripts/demo.py`. It follows the evaluation protocol of S2-11 (pull request
for #12, section "Protocol" of `splits/README.md`). Nothing here has been
recorded yet; every value shown as `…` comes from the final run.

| Item | Choice |
|---|---|
| Goal | show that the submitted code was run by us (setup, main experiment, results), then one verification system making three decisions: a correct accept, a correct reject and an error |
| Model | our CO3Net trained on the Tongji **train** split, **seed 0**, one of the three final seeds (0, 1, 2); seed 42 is for development only. CCNet can replace it, same script |
| Data | Tongji **test** split only; never 11K Hands (`data/README.md`), never a palm of a member or classmate |
| Threshold | the FAR = 1e-4 threshold chosen on the Tongji **val** split, fixed before the demo |
| Length | about 8 minutes; the final-project brief (section 4) requires 5–10 |
| Language | Vietnamese narration (required) with Vietnamese subtitles (encouraged) |
| Code version | recorded on the exact commit that is submitted (tag `final`), shown at the start |
| Shared with | the lecturer and the TAs only: Google Drive or OneDrive link in `url.txt`; never on social media |
| Recorded and edited by | M2 Khoa (F-16); reviewed by M1 |

## 1. Storyboard

| # | Time | On screen | Said |
|---|---|---|---|
| 1 | 0:00–0:20 | Title, course, group, paper citation; line "Public research dataset. All palm images are pixelated."; then `git rev-parse HEAD` and `git status` (clean) in the repository | Which commit is run, and that it is the submitted one |
| 2 | 0:20–1:10 | Pipeline diagram: ROI → network → 2,048-d vector → `arccos(cos)/π` → compare with threshold | The problem (do two palm images come from the same palm?) and the method; lower distance = more similar; test people were never seen in training |
| 3 | 1:10–2:10 | Machine (CPU, GPU, RAM), Python and PyTorch versions; the installation steps of the README; `pytest` | Hardware and setup, exactly as the README describes |
| 4 | 2:10–3:50 | Main experiment: the `scripts/train.py` command and its log, then the end of the log and the evaluation of the saved model | What is trained, on which split, with which seed. The skipped part is announced |
| 5 | 3:50–5:10 | Output of `scripts/evaluate.py`: table, ROC and DET curves, next to the tables of our report and of the papers | Our numbers equal those of the report; how far they are from the papers and why. Only the *original protocol* rows are compared with the papers |
| 6 | 5:10–5:30 | The demo command starts; model, seed, threshold and its source (`scores_val.npz`) are printed | The threshold was chosen on the validation people, not on the people shown here |
| 7 | 5:30–6:05 | **Enrolment**: the session 1 image of palm A (pixelated) becomes a stored template. **Genuine pair**: probe of session 2 (pixelated), distance `…`, threshold `…`, decision | Enrolment stores one vector, not the image. Same palm, two sessions; distance below the threshold → accept |
| 8 | 6:05–6:25 | **Impostor pair**: same template, probe of another person | Different person; distance above the threshold → reject |
| 9 | 6:25–7:05 | **Failure case**: pair, distance, threshold, wrong decision in red, true label | Which error it is (false accept or false reject), how it was chosen, and its probable cause (section 2) |
| 10 | 7:05–7:25 | Genuine / impostor histograms of the test split with the threshold and the three pairs marked | The failure lies in the overlap of the two distributions; how rare it is: FAR `…`, FRR `…` with confidence interval |
| 11 | 7:25–8:05 | Extension results (F-14, F-15, F-19, F-20), those that are finished | One sentence per extension. Left out if none is finished; the video is then about 7:40 long |
| 12 | 8:05–8:20 | Limitations | Results hold for these datasets; no liveness detection |

Rules for scenes 3–5, from the brief:

* Long training is fast-forwarded or cut, and the skipped time is written on the
  screen (for example "skipped: 3 h 12 min", read from the log). Nothing else
  is cut inside a run, and no result is edited or replaced.
* The numbers and curves come from the commands in the video, on the submitted
  commit, and must equal those of the report. So recording starts only after
  the code and the result tables are frozen.
* Scene 4 needs the machine used for training (F-06, F-09). If M2 does not have
  it, the member who runs the training records that scene with the same rules.

For scenes 7–9, each pair screen shows the same five fields: neutral label ("Palm A, session
1"), distance, threshold, decision (ACCEPT / REJECT), truth (genuine /
impostor). File names and palm ids are not shown (section 3).

## 2. How the samples are chosen

The rules are fixed now, before any model exists, so that nobody can pick
pairs that look good.

### Genuine and impostor pairs

Drawn at random from `splits/tongji/test.txt` with seed 42, without looking at
scores (this seed only fixes the draw; it is not the training seed of the
model). The impostor is a different **person**, not the other hand of the same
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

The brief asks for the cause of the error. Before recording, and off camera, M2:

1. compares the probe with all 10 enrolled images of the same palm: if only one
   of the 10 distances is on the wrong side, one image is the likely problem;
   if most are, the two palms (or the two sessions) really look alike (or
   different) to the network;
2. looks at the two original ROIs for a visible reason (shifted crop, blur,
   lighting, similar main lines).

The video reports what was observed and calls the cause *probable*: one pair
cannot prove it.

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
  Only the finished video leaves the machine, after the check below,
  and only through the link given to the lecturer and the TAs.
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
| Record screen and voice | OBS Studio, at least 1920 × 1080, terminal font large enough to read | raw recording, `demo_outputs/` |
| Cut, titles, subtitles | Shotcut | final `.mp4` |
| Second person watches the whole video | M1 | go / no-go |
| Upload, give view access to the lecturer and the TAs, write the link in `url.txt` | Google Drive or OneDrive | link |

Check before sharing:

- [ ] no clear palm image in any frame, including transitions and terminal output
- [ ] no file name, palm id, subject id, token or personal data visible
- [ ] genuine, impostor and failure cases all shown with distance, threshold and decision
- [ ] threshold, numbers and curves equal those of the final report
- [ ] commit hash shown at the start and equal to the submitted commit
- [ ] skipped training time written on the screen; no result cut or edited
- [ ] 5–10 minutes, introduction at most 1 minute, Vietnamese narration, text readable at 1080p
- [ ] link opens for the lecturer and the TAs, and is not public
- [ ] dataset and paper cited

If the trained model is not ready in time, the same script and rules are used
with the Fusion Code baseline (F-08), which needs no GPU.

## 6. Requirements covered

| Requirement | Where |
|---|---|
| Seminar 2 brief, §3, part 4: steps that will be recorded | section 1 |
| Seminar 2 brief: genuine, impostor and wrong-decision samples | section 2 |
| Seminar 2 brief: how the biometric data is blurred | section 3 |
| Final brief, §4: introduction, at most 1 minute | scene 2 |
| Final brief: environment and installation | scene 3 |
| Final brief: main experiment, command and log | scene 4 |
| Final brief: results against the report and the paper | scene 5 |
| Final brief: enrolment, then genuine, impostor and wrong decision, explained | scenes 6–10 |
| Final brief: extension, if any | scene 11 |
| Final brief: 1080p, narration, commit hash, data and sharing rules | first table, sections 3 and 5 |
