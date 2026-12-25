# Fusion Code baseline — design (S2-14)

Hand-crafted baseline from G. Lu, D. Zhang, W. K. Kong, and M. Wong,
"A palmprint authentication system," *Handbook of Biometrics*, ch. 9, 2008
(the book chapter analysed in Seminar 1). The chapter summarises the PolyU
on-line palmprint system. It describes four **circular** zero-DC Gabor filters
with magnitude-based fusion (p. 177), the same method as [FC], but it gives
neither the values of u and σ nor the ROI and code sizes. Those come from two
original papers of the same group. The chapter cites [PC] (its ref. 21) and,
for Fusion Code, the 2006 journal version [FC06] (its ref. 11), not [FC]:

* **[FC]** A. W.-K. Kong and D. Zhang, "Feature-level fusion for effective
  palmprint authentication," in *Proc. Int. Conf. Biometric Authentication
  (ICBA)*, LNCS, Springer, 2004, doi: 10.1007/978-3-540-25948-0_103 — Fusion Code, Eqs. (1)–(9).
* **[PC]** D. Zhang, W.-K. Kong, J. You, and M. Wong, "Online palmprint
  identification," *IEEE Trans. PAMI*, vol. 25, no. 9, pp. 1041–1050, 2003 —
  PalmCode: zero-DC adjustment (Eq. 2), mask, matching (Eq. 3).
* **[FC06]** A. Kong, D. Zhang, and M. Kamel, "Palmprint identification using
  feature-level fusion," *Pattern Recognit.*, vol. 39, no. 3, pp. 478–487,
  2006, doi: 10.1016/j.patcog.2005.08.014 — later journal version, **not**
  the one implemented here.

We implement the **first version** of Fusion Code ([FC]: four circular Gabor
filters, magnitude-based fusion). [FC06] uses elliptical Gabor filters; it is
out of scope.

Implementation: `fusion_code.py` (task F-08). This file is the design that
F-08 must follow; any deviation is recorded in §7. The interface is fixed in §9.

**Book chapter pages** (Handbook of Biometrics, ch. 9, pp. 171–187; checked
2026-12-26):

| Item | Chapter | Original paper |
|---|---|---|
| ROI extraction (central part of the palm) | §9.3.1, pp. 174–176, Fig. 9.4; ROI size not stated | [PC] §2.2, size not stated |
| four circular zero-DC Gabor filters, θ = 0, π/4, π/2, 3π/4 | §9.3.2, p. 177, Eq. (9.1) | [FC] §2, Eq. 1; [PC] Eqs. 1–2 |
| values of u and σ | not stated | [FC] §2, [PC] §3.1 |
| fusion rule, maximum magnitude | §9.3.2, p. 177, steps 2–3 | [FC] Eq. 4 |
| 2-bit phase coding | §9.3.2, p. 177, Eqs. (9.2)–(9.5) | [FC] Eqs. 5–8 |
| masked normalised Hamming distance | §9.3.3, p. 178, Eq. (9.6) | [FC] Eq. 9 = [PC] Eq. 3 |
| translations −2 … 2, minimum distance kept | §9.3.3, p. 178 | [FC] §3, [PC] §3.2 |

Two details of the chapter are **not** copied:

* Eq. (9.5) prints "h_i = 1 if Im[G_k * I] < 0", the same value as Eq. (9.4).
  This is a misprint; the bit must be 0, as in [FC] Eqs. 7–8.
* Eq. (9.1) removes the DC with the closed-form term exp(−2(πωσ)²). We subtract
  the mean of the sampled filter ([PC] Eq. 2), which is exactly zero-DC on the
  finite 35 × 35 window.

**Reference value (cited as the 2006 version).** Fusion Code on Tongji has
**EER = 0.0731 %** in **Table I of CO3Net** (p. 7) and **Table I of CCNet**
(p. 5164). Both papers cite **[FC06]** for it (CO3Net ref. [24], CCNet
ref. [19]), not [FC]. It is not a result of [FC06] itself: Tongji was published
in 2017, and CO3Net states that the compared methods were "reproduced by
MATLAB or Python" (p. 7) without giving the filter settings. The value is
therefore a reference and **not a target** for our [FC] implementation: the
version of the method may differ and the protocol does (§6).

---

## 1. Pipeline

```
ROI I (128×128, uint8, Tongji)
  └─► 4 zero-DC complex Gabor filters G_j, θ_j ∈ {0, π/4, π/2, 3π/4}     (§2)
        └─► responses R_j = G_j * I            (complex, 128×128 each)
              └─► sample every 4 px → 32×32 grid                          (§3)
                    └─► fusion: k = argmax_j |R_j|                        [FC] Eq. 4
                          └─► phase of R_k → 2 bits (h_r, h_i)             [FC] Eqs. 5–8
                                + mask (32×32)                            [PC] §3.1
Template = (code_R, code_I, mask): 3 × 32 × 32 bits = 384 bytes            [FC] §5
Matching = masked normalised Hamming distance, min over ±2 cell shifts    [FC] Eq. 9
```

## 2. Gabor filter bank

Circular Gabor filter ([FC] Eq. 1, identical to [PC] Eq. 1):

$$
G(x,y,\theta,u,\sigma) = \frac{1}{2\pi\sigma^2}
\exp\!\Big(-\frac{x^2+y^2}{2\sigma^2}\Big)\,
\exp\!\big(2\pi i\,(u x\cos\theta + u y\sin\theta)\big)
$$

Zero-DC adjustment ([PC] Eq. 2), applied to every filter, size $(2n+1)^2$:

$$
\tilde G[x,y] = G[x,y] - \frac{1}{(2n+1)^2}\sum_{i=-n}^{n}\sum_{j=-n}^{n} G[i,j]
$$

(only the real part changes; the imaginary part already has zero mean by odd
symmetry — [PC] §3.1). This makes the code independent of image brightness;
using only the phase also makes it independent of contrast ([FC] §2.1).

| Parameter | Value | Source |
|---|---|---|
| orientations θ | 0, π/4, π/2, 3π/4 | chapter p. 177, [FC] §2 |
| frequency u | 0.0916 cycles / pixel | [FC] §2, [PC] §3.1 (tuned on PolyU) |
| Gaussian σ | 5.6179 px | [FC] §2, [PC] §3.1 |
| filter size 2n+1 | **35** (n = 17) | **not given** in the papers; our choice: n = ⌈3σ⌉ = 17 keeps > 99 % of the Gaussian envelope. Same 35×35 size as the largest learnable Gabor kernel of CO3Net/CCNet (CB1), which makes the comparison fair |
| convolution border | reflect padding, output 128×128 | not given; our choice (Tongji ROIs have no black border, see §4) |

Note: the learnable Gabor layer of CO3Net/CCNet also subtracts the kernel
mean (`docs/code_paper_mapping.md`, note (c)) — the same zero-DC idea as
[PC] Eq. 2, applied there to a real-valued kernel.

## 3. Sampling, fusion and coding

* **Sampling.** [PC] reports 2,048 dimensions (§3.1; = 2 × 32 × 32 bits) and 384 bytes
  for feature + mask (= 3 × 32 × 32 bits), i.e. a **32 × 32** code. From a
  128 × 128 ROI we keep every 4th response, at pixel centres
  `2, 6, …, 126` (offset 2 so the grid is centred). The papers do not say
  where the grid starts; this is our choice.
* **ROI size: chapter → Tongji.** [PC] gives a 2,048-dimensional feature
  and 384 bytes with the mask, from which the 32 × 32 code size follows; it does
  not state the size of the PolyU ROI (only "a fixed size", §2.2). The chapter
  does not state it either: it only says that the central part is extracted
  (pp. 175–176) from images of 384 × 284 pixels (p. 178). The Tongji ROIs are
  already 128 × 128 (`data/README.md`), so we keep the **code size** of the
  papers (32 × 32, 384-byte template) and adapt the sampling step to it:
  step = 128 / 32 = 4 px. The Gabor parameters (σ, u in pixels) are **not**
  rescaled: they assume the PolyU pixel size, which is the main adaptation
  risk (see §7, "Gabor parameters").
* **Fusion rule** ([FC] Eq. 4): at each grid point, $k = \arg\max_j M_j$,
  $M_j = |G_j * I|$. Ties (measure-zero for real images) take the lowest $j$.
* **Coding** ([FC] Eqs. 5–8): with $P_k \in [0, 2\pi)$ the phase of the
  winning response,

  | $P_k$ | $(h_r, h_i)$ |
  |---|---|
  | $[0, \pi/2)$ | (1, 1) |
  | $[\pi/2, \pi)$ | (0, 1) |
  | $[\pi, 3\pi/2)$ | (0, 0) |
  | $[3\pi/2, 2\pi)$ | (1, 0) |

  i.e. $h_i = 1 \iff P_k \in [0,\pi)$ and $h_r = 1 \iff P_k \in [0,\pi/2)\cup[3\pi/2,2\pi)$
  — essentially the signs of the imaginary and real parts. Compute $P_k$ with
  `np.angle(...) % (2π)` and apply the table literally so the boundary cases
  follow [FC]. The chapter (p. 177) uses Re ≥ 0 and Im ≥ 0 instead, which
  differs only when a part is exactly 0.
* The orientation index $k$ itself is **not** stored ([FC] §3: "the feature
  format is exactly the same as that of PalmCode").

## 4. Mask

[PC] §3.1 masks non-palm pixels (black platform border in the PolyU device)
with an intensity threshold. Tongji ROIs are already cropped inside the palm
(checked on all 12,000 ROIs, 2026-12-26: all 128 × 128, darkest pixel ≥ 45 in
99 % of them, no 4×4 border cell with mean < 25), so:

* default: **mask = all ones** (every code cell valid);
* option `mask_threshold` (default `None`): cells whose 4×4 ROI block has mean
  intensity below the threshold are masked — kept so the same code runs on
  11K Hands in F-14. Measured on the 5,350 extracted ROIs
  (2026-12-26): all 128 × 128, at least 99.9 % of every ROI lies on the hand
  mask; 124 ROIs have a 4×4 border cell with mean < 25 and 293 have one with mean
  ≥ 250. A lower threshold cannot mask bright cells, so the default stays
  all ones; F-08 checks these ROIs before enabling the option.

## 5. Matching

Normalised Hamming distance ([FC] Eq. 9 = [PC] Eq. 3), for templates P, Q with
real bits R, imaginary bits I and mask M on an N × N grid (N = 32):

$$
D_0(P,Q) = \frac{\sum_{i,j} P_M \wedge Q_M \wedge \big( (P_R \otimes Q_R) + (P_I \otimes Q_I) \big)}
{2 \sum_{i,j} P_M \wedge Q_M}
$$

⊗ = XOR, ∧ = AND, + = integer sum (so each cell contributes 0, 1 or 2).
$D_0 \in [0, 1]$, 0 = identical.

* **Translation** ([FC] §3, [PC] §3.2): shift Q by $(\Delta x, \Delta y) \in
  \{-2,\dots,2\}^2$ **cells** (25 shifts; one cell = 4 ROI pixels, so ±8 px),
  compute $D_0$ on the overlapping part only (cells shifted in from outside
  count as masked), keep the **minimum**.
* Score = that minimum distance. It is a **distance**, so
  `scripts/evaluate.py` is used without `--similarity`.
* Guard: if the overlap has 0 valid cells, return 1.0 (worst score).

## 6. Evaluation protocol and output

Same protocol as the networks (owned by S2-11 / `splits/README.md`):

* no training — the baseline uses no training images; `train.txt` is unused;
* **val split**: enrolment = session 1, probe = session 2; all probe × enrolled
  pairs; genuine = same palm id, impostor = different palm id. Threshold
  (EER threshold, threshold at FAR = 1e-3 / 1e-4) chosen **here only**;
* **test split**: same pairing, scores only — thresholds come from val;
* output: `results/fusion_code/scores_val.npz`, `scores_test.npz` with arrays
  `genuine`, `impostor` (float32 distances), then

  ```bash
  python scripts/evaluate.py --scores results/fusion_code/scores_test.npz \
      --threshold-from results/fusion_code/scores_val.npz \
      --far 1e-2 1e-3 1e-4 --plot results/fusion_code --name "Fusion Code"
  ```

* Pair counts (val and test each have 120 palms × 10 images per session,
  `splits/README.md`): genuine = 120 × 10 × 10 = 12,000, impostor = 120 × 119 × 100 =
  1,428,000. The exact numbers are reported by S2-11.
* Cost: 25 shifts × ~1.4 M pairs × 1,024 cells. Encode each split once,
  pack bits (`np.packbits`) and use XOR + popcount on whole enrolment
  matrices; this runs on CPU in minutes. No GPU needed.

* **11K Hands (F-14)** has a single session, so the session 1 → session 2
  pairing above does not apply; the enrolment rule for it is fixed in S2-11.
  Input: `splits/11khands/{val,test}.txt`, paths `roi/<stem>.png` relative to
  `data/11khands` (128 × 128 grayscale, right palms mirrored). The Fusion Code
  parameters stay the same as for Tongji.
* Secondary run on the papers' lists: F-08 also scores the official closed-set
  lists of the CCNet repository (`data/train_Tongji.txt` = session 1 as
  enrolment, `data/test_Tongji.txt` = session 2 as probes; 6,000 images and
  600 palms each, checked). All pairs give 60,000 genuine and 35,940,000
  impostor scores, the counts reported by both papers. This removes the
  protocol difference only. The published 0.0731 % may be quoted next to it
  **only** with the note that the papers cite [FC06], so a gap is not evidence
  of an implementation error.

Fixed parameters live in `baselines/fusion_code/config.yaml`
(`u`, `sigma`, `ksize`, `orientations`, `stride`, `offset`, `max_shift`,
`mask_threshold`); CLI arguments: `--split-dir`, `--data-root`, `--out`.
No seed is needed (the method is deterministic).

## 7. Differences from the book / papers (for report §2)

| Item | Book / papers | Ours | Why |
|---|---|---|---|
| Data | PolyU contact device: 7,752 images, 386 palms ([FC] §4); 8,025 images, 400 palms (chapter p. 178) | Tongji contactless ROIs, 128 × 128 | main dataset of CO3Net/CCNet; fair comparison |
| Gabor parameters | tuned on PolyU ([PC] §3.1) | same values, **not re-tuned** | re-tuning on Tongji would need the val split and would turn the baseline into a tuned method; can be a small ablation in F-08 if time allows |
| Filter size | not stated | 35 × 35 | ±3σ, see §2 |
| Mask | intensity threshold for platform border | all ones by default | Tongji ROIs have no border |
| Translation range | ±2 (feature cells) | ±2 cells = ±8 px | same as papers; contactless ROIs may need a larger range — record EER vs `max_shift` ∈ {2, 3, 4} as a secondary result |
| Protocol | all-vs-all matching of the whole database | identity-disjoint val/test, session 1 → session 2, threshold on val | course rule; same protocol as our networks |

## 8. Tests to write with F-08 (`tests/test_fusion_code.py`, synthetic only)

1. Every filter of the bank has |mean| < 1e-10 (zero DC) and size 35 × 35.
2. `encode` returns `code` of shape (2, 32, 32) and `mask` (32, 32), dtype bool.
3. Brightness/contrast invariance: `encode(a·I + b)` == `encode(I)` for a > 0.
4. `match(t, t) == 0`; `match` is symmetric; result in [0, 1].
5. A synthetic image shifted by 4 px (1 cell) matches itself with distance 0
   when `max_shift ≥ 1`, and > 0 when `max_shift = 0`.
6. A fully masked template returns 1.0.

## 9. Interface of `fusion_code.py` (for F-08)

The stub signatures are **kept** for `encode` and `match`; `encode` gets the
filter bank and sampling parameters as arguments (no hard-coded
hyper-parameters, CONTRIBUTING §5.1), and one helper builds the bank.

```python
def gabor_bank(u: float, sigma: float, ksize: int,
               orientations: Sequence[float]) -> np.ndarray:
    """Zero-DC complex Gabor bank, shape (J, ksize, ksize) -- [FC] Eq. 1, [PC] Eq. 2."""

def encode(roi: np.ndarray, bank: np.ndarray, step: int = 4, offset: int = 2,
           mask_threshold: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """ROI (H, W) uint8 or float -> (code, mask).

    code: bool (2, H/step, W/step) = [h_r, h_i]  -- [FC] Eqs. 4-8
    mask: bool (H/step, W/step), True = valid cell
    """

def match(code_a: np.ndarray, mask_a: np.ndarray, code_b: np.ndarray,
          mask_b: np.ndarray, max_shift: int = 2) -> float:
    """Min masked normalised Hamming distance over +-max_shift cells, in [0, 1]
    -- [FC] Eq. 9. Returns 1.0 if no valid overlap."""
```

CLI (writes the `.npz` files of §6):

```bash
python baselines/fusion_code/fusion_code.py \
    --config baselines/fusion_code/config.yaml \
    --data-root data/tongji --split-dir splits/tongji --out results/fusion_code
```

Input: list files `splits/tongji/{val,test}.txt`
(`<path relative to data/tongji> <palm_id> <subject_id>`, written by S2-12).
Output: `scores_val.npz`, `scores_test.npz` (`genuine`, `impostor`, float32
distances) — read by `scripts/evaluate.py` without `--similarity`.
