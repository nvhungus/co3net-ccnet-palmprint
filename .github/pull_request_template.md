## What & why

<!-- One or two sentences. Title format: <type>(<scope>): <subject> -->

Closes #

**Task ID** (from ASSIGNMENT.md): S2-__ / F-__

## Definition of Done (copied from the issue)

<!-- Copy the "Definition of Done" checklist of the linked issue here and tick what this PR
     completes. Explain every unticked item under "Notes for the reviewer" (done in a later
     PR? not applicable?). The issue is closed only when every item is ticked. -->

- [ ] …

## How it was tested

<!-- Commands you ran and their result, e.g. `pytest -q` -> 18 passed; for experiments: config + seed + metrics. -->

## Checklist (all MUST be ticked before review; same for every PR)

- [ ] This task is assigned to me in `ASSIGNMENT.md`; the branch is named `<type>/<issue>-<desc>`
- [ ] I only changed files my task requires; owners of other touched files are asked for comments
- [ ] `ruff check .` and `pytest` pass locally
- [ ] New/changed functions have docstrings (with paper section/equation for method code) and tests
- [ ] `docs/code_paper_mapping.md` is updated if I implemented part of a paper
- [ ] No biometric data, weights, score dumps, archives, `.env` or keys (`git diff --stat origin/main...` checked)
- [ ] No hard-coded paths / hyper-parameters / seeds (they are in `configs/` or CLI args)
- [ ] All commits are mine, from my own account, in the required message format

## AI tools

- [ ] No AI tool was used
- [ ] AI was used and it is logged in `docs/AI_USAGE.md` in this PR (what it wrote, how I checked it; `CONTRIBUTING.md` §10)

## Notes for the reviewer

<!-- Anything that needs special attention, open questions, follow-up issues. -->
