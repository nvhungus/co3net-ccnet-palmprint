# Data

**Nothing in this folder except this README is committed.** Biometric images
must never be pushed to GitHub (course rule + dataset terms of use).

## Datasets

Counts for the papers' datasets are those reported in the CO3Net / CCNet
papers (Sec. IV-A); counts for 11K Hands were measured on the downloaded
files. Access procedures were checked on the official pages on 2026-12-16
(Tongji, IITD, PolyU) and 2026-12-23 (11K Hands).

| Dataset | Sensor | Images | Palms | Our use | How to get it |
|---|---|---|---|---|---|
| **Tongji Contactless Palmprint** | contactless | 12,000 | 600 (300 people) | **main dataset**: reproduction, our protocol, ablations | **Public download, no request needed.** Official page <https://cslinzhang.github.io/ContactlessPalm/> → link **"ROI Images"** (Google Drive) |
| **11K Hands** | contactless (digital camera, white background, full-hand photos) | 11,076 (5,396 palmar) | 375 palmar hands of 189 people | **second dataset**: cross-dataset test Tongji ↔ 11K Hands (F-14), after our own ROI extraction (F-18) | **Public download, no account needed.** Official page <https://sites.google.com/view/11khands> → "Hand images" (632 MB) and "Metadata (*.csv)" (Google Drive) |
| IITD Touchless Palmprint v1.0 | contactless | 2,601 (≈ 5 per palm) | left + right hands of 230 users | not used (access not granted) | **Online application form**, linked from <https://www4.comp.polyu.edu.hk/~csajaykr/IITD/Database_Palm.htm>; a username / password for the download area is sent by e-mail |
| PolyU Palmprint II | contact | 7,752 | 386 | optional | **Official download page not found** on the PolyU Biometrics site (checked 2026-12-16). Ask the TA before planning anything on it |
| PolyU Multispectral | contact, 4 spectra | 6,000 / spectrum | 500 (CO3Net) / 600 (CCNet) | optional | same as PolyU Palmprint II |

## Terms of use and how we comply

**Tongji**
* The official page states **no license or terms**. We still treat it as
  research / course use only and cite the dataset paper.
* **Every member downloads it from the official page.** We do not keep a
  shared copy and never re-upload the images (GitHub, shared or public
  Drive, report figures, unblurred demo video).

**11K Hands**
* The official page states only: "The dataset is FREE for reasonable
  academic fair use" and that the files "could be protected by copyright".
  There is no formal license, so we apply the same rules as for Tongji:
  course / research use only, cite the dataset paper, **every member
  downloads it from the official page**, no re-upload anywhere.
* The images show the whole hand (sometimes rings or nail polish), so they
  are **never used in the demo video**; 11K Hands results appear only as
  numbers and plots.

**IITD v1.0** (terms page linked from the application form; kept for the
record, the dataset is not used)
* "publicly available for academic use only", free of charge; commercial
  use is prohibited.
* "The distribution of this database to any parties that have not read and
  agreed to the terms and conditions of usage is strictly prohibited."
  → every member who needs IITD submits the application form **personally**;
  downloaded files are not passed around.
* Any publication using it must cite the two references below and name it
  "IIT Delhi Palmprint Image Database version 1.0".

**PolyU Palmprint II / Multispectral**
* Terms unknown (official page not found). Not used until a legitimate
  source is confirmed.

## Access status

Update this table in the PR that changes the status.

| Dataset | Member | Date | Status |
|---|---|---|---|
| Tongji | M1 Hùng (S2-01) | 2026-12-16 | downloaded; 12,000 images verified. Other members: download it yourself (steps below) |
| 11K Hands | M1 Hùng (S2-01) | 2026-12-23 | downloaded; 11,076 images = 11,076 metadata rows, 0 missing files. Other members: download it yourself (steps below) |
| IITD | M1 | 2026-12-16 | application form submitted; access **not granted** → replaced by 11K Hands |
| PolyU / Multispectral | — | 2026-12-16 | official source not found |

## Dataset citations

* **Tongji:** L. Zhang, L. Li, A. Yang, Y. Shen, and M. Yang, "Towards
  contactless palmprint recognition: A novel device, a new benchmark, and a
  collaborative representation based identification approach," *Pattern
  Recognit.*, vol. 69, pp. 199–212, 2017, doi: 10.1016/j.patcog.2017.04.016.
* **11K Hands:** M. Afifi, "11K Hands: Gender recognition and biometric
  identification using a large dataset of hand images," *Multimedia Tools
  Appl.*, vol. 78, no. 15, pp. 20835–20854, 2019,
  doi: 10.1007/s11042-019-7424-8.
* **IITD** (required by its terms of use; not used):
  * A. Kumar, "Incorporating cohort information for reliable palmprint
    authentication," in *Proc. ICVGIP*, Bhubaneswar, India, Dec. 2008,
    pp. 583–590.
  * Y. Feng and A. Kumar, "BEST: Building evidences from scattered templates
    for accurate contactless palmprint identification," *Pattern Recognit.*,
    2023, Art. no. 109422.
  * The CO3Net / CCNet papers cite IITD as A. Kumar and S. Shekhar, "Personal
    identification using multibiometrics rank-level fusion," *IEEE Trans.
    Syst., Man, Cybern. C*, vol. 41, no. 5, pp. 743–752, 2011.
* **PolyU Palmprint II:** D. Zhang, W.-K. Kong, J. You, and M. Wong, "Online
  palmprint identification," *IEEE Trans. Pattern Anal. Mach. Intell.*,
  vol. 25, no. 9, pp. 1041–1050, 2003.
* **PolyU Multispectral:** D. Zhang, Z. Guo, G. Lu, L. Zhang, and W. Zuo,
  "An online system of multispectral palmprint verification," *IEEE Trans.
  Instrum. Meas.*, vol. 59, no. 2, pp. 480–490, 2010.

## Expected layout

```
data/
├── archives/
│   ├── tongji_roi.rar           # Tongji "ROI Images" archive (98 MB), kept for re-extraction
│   ├── 11khands_images.zip      # 11K Hands "Hand images" archive (632 MB)
│   └── 11khands_handinfo.csv    # 11K Hands metadata (copied to data/11khands/HandInfo.csv)
├── tongji/              # extracted ROI images (237 MB)
│   ├── session1/        # 00001.bmp … 06000.bmp
│   └── session2/        # 00001.bmp … 06000.bmp
├── 11khands/
│   ├── Hands/           # Hand_0000002.jpg … Hand_0011744.jpg (11,076 JPEG, 1600 × 1200 RGB)
│   └── HandInfo.csv     # metadata, one row per image
├── tongji_all.txt       # written by `prepare_data.py --write-list` (S2-12):
│                        # "<path relative to data/tongji> <palm_id> <subject_id>"
└── 11khands_all.txt     # same, palmar images only, paths relative to data/11khands
```

## Getting Tongji (every member, once)

1. Open <https://cslinzhang.github.io/ContactlessPalm/> and download
   **"ROI Images"** (Google Drive, file `ROI.rar`, 98 MB). Not "Original Images".
2. Rename it to `tongji_roi.rar` and move it to `data/archives/`.
3. Extract it into `data/tongji/` (the archive has no top-level folder):

   ```powershell
   # Windows PowerShell (built-in tar.exe reads .rar; Git Bash's tar does not)
   New-Item -ItemType Directory -Force data/tongji
   tar -xf data/archives/tongji_roi.rar -C data/tongji
   ```
   ```bash
   # Linux / Colab
   mkdir -p data/tongji && unrar x data/archives/tongji_roi.rar data/tongji/
   ```
4. Check: `python scripts/prepare_data.py --dataset tongji --root data/tongji`
   must print `found 12000 images`.
5. `git status` must not show anything under `data/` (it is git-ignored).

## Tongji file-naming rule

Checked on the downloaded archive (2026-12-16) and in the official
`data/genText.py` of both repositories:

* Files: `session{1,2}/NNNNN.bmp`, `NNNNN` = `00001` … `06000` in each
  session; 8-bit grayscale BMP, 128 × 128 pixels (sampled).
* **Palm id** = `(NNNNN - 1) // 10` → 0 … 599: ten consecutive files per palm
  in each session, and the same `NNNNN` in `session1` and `session2` is the
  same palm. This is exactly the rule of the official `genText.py`
  (`userID = int((userID-1)/10)`).
* **Session** = folder name.
* **Subject (person)** = `palm_id // 2` → 0 … 299: palms `2k` and `2k+1` are
  the two hands of one person. Not encoded in the file name nor stated on the
  dataset page; implied by the official `genText.py` (commented-out filter
  `userID % 2 != 0` for a `test_right.txt` list) and **supported by a check
  on the images in S2-12** (palms `2k`, `2k+1` share their capture
  conditions; details in [`splits/README.md`](../splits/README.md)).
* The official list files contain paths like `./TongJi/session1/00001.bmp 0`
  (folder `TongJi`, relative to the official repository). To run the original
  code (S2-02, S2-03), regenerate the lists so they point to `data/tongji/`
  and keep them **outside** the submodule (do not add files inside
  `third_party/`).

Then (only needed to re-create the committed split files):

```bash
python scripts/prepare_data.py --dataset tongji --root data/tongji --write-list
python scripts/make_splits.py --list data/tongji_all.txt --out splits/tongji --seed 42
```

## Getting 11K Hands (every member who needs it, once)

1. Open <https://sites.google.com/view/11khands>, section **Download**, and
   download only **"Hand images"** (632 MB, file `Hands.zip`) and
   **"Metadata (*.csv)"** (file `HandInfo.csv`). Google Drive warns that it
   cannot scan the large file for viruses → "Download anyway". The other items
   (source code, skin masks, trained models, 10-fold splits) are not needed.
2. Rename and move them:

   ```bash
   mv ~/Downloads/Hands.zip    data/archives/11khands_images.zip
   mv ~/Downloads/HandInfo.csv data/archives/11khands_handinfo.csv
   ```
3. Extract (the archive contains one folder `Hands/`):

   ```bash
   mkdir -p data/11khands
   unzip -q data/archives/11khands_images.zip -d data/11khands
   cp data/archives/11khands_handinfo.csv data/11khands/HandInfo.csv
   ```
4. Check: `python scripts/prepare_data.py --dataset 11khands --root data/11khands`
   must print `found 11076 images`.

## 11K Hands facts (measured on 2026-12-23)

* `HandInfo.csv` columns: `id, age, gender, skinColor, accessories,
  nailPolish, aspectOfHand, imageName, irregularities`.
* `aspectOfHand` ∈ {`dorsal right` 2,892, `palmar right` 2,813,
  `dorsal left` 2,788, `palmar left` 2,583}. **We use only `palmar *`**:
  5,396 images, 189 subjects (one subject has dorsal images only).
* **Identity unit = palm** = (`id`, `aspectOfHand`), like Tongji's palm id:
  375 palmar hands; 186 subjects have both palms.
* Images per palmar hand: min 2, median ≈ 13, max 71 (unbalanced);
  363 hands have ≥ 5 images, 258 have ≥ 10.
* 1,404 palmar images have `accessories = 1` (rings, watches…), 71 have
  `irregularities = 1`. Whether to drop them is decided in F-18 and reported.
* **Single session** (no time gap between captures, unlike Tongji).
* **No ROI is provided**: the files are full-hand photos, 1600 × 1200 RGB
  (sampled), hand on a white background. F-18 extracts a palm ROI (valley
  points between fingers → rotate → crop → 128 × 128 grayscale) so that the
  same networks can run on both datasets.
* For the identity-disjoint split, group by **subject** (`id`), so that the
  two palms of one person never end up in different splits.

## Notes

* The official repositories ship their own `train_*.txt` / `test_*.txt`
  lists (closed-set, session-based). Use them only to reproduce the papers'
  numbers; our main protocol uses the identity-disjoint lists in `splits/`.
* Trained weights are not data, but they are not committed either: store
  them in the team's Drive folder and put the link in the main README.
