# Data

**Nothing in this folder except this README is committed.** Biometric images
must never be pushed to GitHub (course rule + dataset licenses).

## Datasets used by the papers

| Dataset | Sensor | Images | Palms | Where to request |
|---|---|---|---|---|
| Tongji Contactless Palmprint (main) | contactless | 12,000 | 600 | Tongji University, Lin Zhang's group: <https://cslinzhang.github.io/ContactlessPalm/> |
| IITD Touchless Palmprint v1 | contactless | 2,601 | — | IIT Delhi / Ajay Kumar: <https://www4.comp.polyu.edu.hk/~csajaykr/IITD/Database_Palm.htm> |
| PolyU Palmprint II | contact | 7,752 | 386 | PolyU Biometrics Research Centre: <https://www4.comp.polyu.edu.hk/~biometrics/> |
| PolyU Multispectral | contact, 4 spectra | 6,000 / spectrum | 500 (CO3Net) / 600 (CCNet) | same as above |

Counts are those reported in the papers (Sec. IV-A). Check that the links are
still current. Use only the official sources and follow each license
(typically: research use only, no redistribution, cite the dataset paper).

**License status** (update when obtained):

| Dataset | Requested by | Date | Status |
|---|---|---|---|
| Tongji | TODO | TODO | not requested |
| IITD | TODO | TODO | not requested |
| PolyU | TODO | TODO | not requested |

## Expected layout

```
data/
├── tongji/          # extracted ROI images, original folder structure kept
├── iitd/
├── polyu/
└── tongji_all.txt   # "<path relative to data/tongji> <palm_id> [<subject_id>]"
```

Then:

```bash
python scripts/prepare_data.py --dataset tongji --root data/tongji
python scripts/make_splits.py --list data/tongji_all.txt --out splits/tongji --seed 42
```

## Notes

* The official repositories ship their own `train_*.txt` / `test_*.txt`
  lists (closed-set, session-based). Use them only to reproduce the papers'
  numbers; our main protocol uses the identity-disjoint lists in `splits/`.
* Store trained weights outside GitHub (e.g. a shared Google Drive folder)
  and put the link in the main README.
