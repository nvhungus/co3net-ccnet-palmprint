# AI usage log

Course rule: AI tools may be used for **debugging and auxiliary code only**,
every use must be declared in the report appendix, and members must
understand all code they submit. Add one row per use **in the same PR**
as the affected change. This table is copied into the report appendix.

| Date | Member | Tool | Purpose | Files / PR | Verified by |
|---|---|---|---|---|---|
| 2026-12-16 | M1 Hùng | Claude (Anthropic) | Generated the repository skeleton: README, `.gitignore`, configs, `src/palmrec/utils/`, `src/palmrec/metrics.py`, `src/palmrec/data/splits.py`, CLI scripts, stubs with TODOs, tests | initial commits `200be09`, `dd2470b` | TODO (team review) |
| 2026-12-16 | M1 Hùng | Claude (Anthropic) | Drafted `ASSIGNMENT.md`, `CONTRIBUTING.md`, `.github/` (CI, CODEOWNERS, templates, rule-check script) and `.pre-commit-config.yaml` | commits `21e9809` … `bc53804` | TODO |
| 2026-12-16 | M1 Hùng | Claude (Anthropic) | Diagnosed pre-commit being blocked by Windows Smart App Control; rewrote the hooks to run as `python -m` modules | PR #1 | TODO |
| 2026-12-16 | M1 Hùng | Claude (Anthropic) | Checked the official dataset pages and corrected the dataset access information (Tongji public download, IITD online form, PolyU page not found) in `data/README.md`, `README.md`, `ASSIGNMENT.md`, `CONTRIBUTING.md`, `scripts/prepare_data.py`; extracted and verified the Tongji ROI archive (counts, names, image size) and documented the file-naming rule from the official `genText.py` | commit `docs(data): correct dataset access procedures and terms` | TODO |
| 2026-12-21 → 2026-12-23 | M6 Phúc | Claude (Anthropic) | S2-05: read the pinned `GaborConv2d` code of CO3Net/CCNet; throw-away scripts (not committed) checked which Gabor parameters receive gradients, kernel zero-mean, per-branch kernel size / orientations / strides / feature-map shapes; drafted row 3, the per-branch table, notes (b), (c), (h), (i) and the Gabor rows of §3 with `file:line` | `docs/code_paper_mapping.md` (PR for #6) | TODO (M6 re-checks every `file:line` and Eq. (1) in the paper PDFs; reviewer M3) |
| 2026-12-23 | M6 Phúc | Claude (Anthropic) | One-time setup from `CONTRIBUTING.md` §1 (virtualenv, `requirements.txt`, `pip install -e .`, pre-commit hooks) and the sign-off edit. Reading `ASSIGNMENT.md` and `CONTRIBUTING.md` is M6's own confirmation | `ASSIGNMENT.md` (sign-off PR, #18) | TODO (M6) |
| 2026-12-23 | M1 Hùng | Claude (Anthropic) | Searched for a second public palmprint dataset after the IITD refusal (checked MPD, 11K Hands, MSpalmprints, WebPalm, XJTU-UP, CASIA, COEP); extracted and verified 11K Hands (counts, metadata, palmar statistics, image size); updated `data/README.md`, `README.md`, `ASSIGNMENT.md` (S2-01, F-14, new F-18), `scripts/prepare_data.py` | commit `docs(data): add 11k hands as second dataset` | TODO |
| 2026-12-23 | M1 Hùng | Claude (Anthropic) | S2-12: wrote `src/palmrec/data/catalog.py` (Tongji / 11K Hands list builders), `check_splits` in `splits.py`, the `--write-list` option of `scripts/prepare_data.py`, the checks in `scripts/make_splits.py` and `tests/test_catalog.py`; generated `splits/tongji/*` and `splits/11khands/*`; checked the Tongji subject rule on the images (brightness/contrast permutation test) | PR for #13 | TODO (M1 re-runs the commands; reviewer M2) |
