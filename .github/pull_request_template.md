## What & why

<!-- One or two sentences. Title format: <type>(<scope>): <subject> -->

Closes #

**Task ID** (from ASSIGNMENT.md): S2-__ / F-__

## How it was tested

<!-- Commands you ran and their result, e.g. `pytest -q` -> 18 passed; for experiments: config + seed + metrics. -->

## Checklist (all MUST be ticked before review)

- [ ] This task is assigned to me in `ASSIGNMENT.md`; the branch is named `<type>/<issue>-<desc>`
- [ ] I only changed files my task requires; owners of other touched files are requested as reviewers
- [ ] `ruff check .` and `pytest` pass locally
- [ ] New/changed functions have docstrings (with paper section/equation for method code) and tests
- [ ] `docs/code_paper_mapping.md` is updated if I implemented part of a paper
- [ ] No biometric data, weights, score dumps, archives, `.env` or keys (`git diff --stat origin/main...` checked)
- [ ] No hard-coded paths / hyper-parameters / seeds (they are in `configs/` or CLI args)
- [ ] All commits are mine, from my own account, in the required message format

## AI tools

- [ ] No AI tool was used
- [ ] AI was used (debugging / auxiliary code only) and it is logged in `docs/AI_USAGE.md` in this PR

## Notes for the reviewer

<!-- Anything that needs special attention, open questions, follow-up issues. -->
