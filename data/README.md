# Data

**Nothing in this folder except this README is committed.** Biometric images
must never be pushed to GitHub (course rule + dataset terms of use).

## Datasets used by the papers

Image and palm counts are those reported in the CO3Net / CCNet papers
(Sec. IV-A). Access procedures were checked on the official pages on
2026-12-16.

| Dataset | Sensor | Images | Palms | Our use | How to get it |
|---|---|---|---|---|---|
| **Tongji Contactless Palmprint** | contactless | 12,000 | 600 (300 people) | **main dataset**: reproduction, our protocol, ablations | **Public download, no request needed.** Official page <https://cslinzhang.github.io/ContactlessPalm/> → link **"ROI Images"** (Google Drive) |
| IITD Touchless Palmprint v1.0 | contactless | 2,601 (≈ 5 per palm) | left + right hands of 230 users | cross-dataset test (F-14) | **Online application form**, linked from <https://www4.comp.polyu.edu.hk/~csajaykr/IITD/Database_Palm.htm>; a username / password for the download area is sent by e-mail |
| PolyU Palmprint II | contact | 7,752 | 386 | optional | **Official download page not found** on the PolyU Biometrics site (checked 2026-12-16). Ask the TA before planning anything on it |
| PolyU Multispectral | contact, 4 spectra | 6,000 / spectrum | 500 (CO3Net) / 600 (CCNet) | optional | same as PolyU Palmprint II |

## Terms of use and how we comply

**Tongji**
* The official page states **no license or terms**. We still treat it as
  research / course use only and cite the dataset paper.
* **Every member downloads it from the official page.** We do not keep a
  shared copy and never re-upload the images (GitHub, shared or public
  Drive, report figures, unblurred demo video).

**IITD v1.0** (terms page linked from the application form)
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
| IITD | M1 (owner of F-14) | TODO | application form not submitted |
| PolyU / Multispectral | — | 2026-12-16 | official source not found |

## Dataset citations

* **Tongji:** L. Zhang, L. Li, A. Yang, Y. Shen, and M. Yang, "Towards
  contactless palmprint recognition: A novel device, a new benchmark, and a
  collaborative representation based identification approach," *Pattern
  Recognit.*, vol. 69, pp. 199–212, 2017, doi: 10.1016/j.patcog.2017.04.016.
* **IITD** (required by its terms of use):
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
│   └── tongji_roi.rar   # the downloaded "ROI Images" archive (98 MB), kept for re-extraction
├── tongji/              # extracted ROI images (237 MB)
│   ├── session1/        # 00001.bmp … 06000.bmp
│   └── session2/        # 00001.bmp … 06000.bmp
├── iitd/                # only after the IITD application is accepted
└── tongji_all.txt       # written by scripts/prepare_data.py (S2-12):
                         # "<path relative to data/tongji> <palm_id> <subject_id>"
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
* **Subject (person)**: not encoded in the file name. The official
  `genText.py` has a commented-out filter `userID % 2 != 0` for a
  `test_right.txt` list, which suggests that palms `2k` and `2k+1` are the two
  hands of one person (subject = `palm_id // 2`). **Not confirmed yet** —
  verify it in S2-12 before using it for the identity-disjoint split.
* The official list files contain paths like `./TongJi/session1/00001.bmp 0`
  (folder `TongJi`, relative to the official repository). To run the original
  code (S2-02, S2-03), regenerate the lists so they point to `data/tongji/`
  and keep them **outside** the submodule (do not add files inside
  `third_party/`).

Then:

```bash
python scripts/prepare_data.py --dataset tongji --root data/tongji
python scripts/make_splits.py --list data/tongji_all.txt --out splits/tongji --seed 42
```

## Notes

* The official repositories ship their own `train_*.txt` / `test_*.txt`
  lists (closed-set, session-based). Use them only to reproduce the papers'
  numbers; our main protocol uses the identity-disjoint lists in `splits/`.
* Trained weights are not data, but they are not committed either: store
  them in the team's Drive folder and put the link in the main README.
