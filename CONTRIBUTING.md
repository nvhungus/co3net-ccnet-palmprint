# Team Rules

These rules are **mandatory** for every member. "MUST" / "MUST NOT" are hard
rules; a PR that breaks one is not merged. The task assignment is in
[`ASSIGNMENT.md`](ASSIGNMENT.md).

Why so strict: the course grades the repository at the **last commit before
the deadline**, compares the **commit history with the task assignment**,
forbids **rewriting history**, and gives **0 points** for pushing biometric
data or breaking the academic-integrity rules. A member who cannot explain
their own code in an oral check can lose up to 50 % of the group grade.

---

## 0. The ten golden rules

1. **MUST NOT** commit directly to `main`. All work goes through a branch and a Pull Request (PR).
2. **MUST** commit only from your **own** GitHub account, with an e-mail verified on that account.
3. **MUST** work only on tasks assigned to you in `ASSIGNMENT.md`, each with its own Issue.
4. **MUST NOT** edit files owned by someone else without that owner's approval on the PR.
5. **MUST NOT** use `git push --force`, `git rebase` on pushed commits, `git commit --amend` on pushed commits, or any other history rewrite.
6. **MUST NOT** commit biometric data, model weights, API keys or `.env` files.
7. **MUST** follow the branch-name and commit-message formats below (CI rejects anything else).
8. **MUST** run `ruff check .` and `pytest` locally before every push; CI must be green before merging.
9. **MUST** be reviewed and merged by the **lead (M1)**: the lead approves every PR of the other members and merges it. The lead's own PRs need no second approval (GitHub does not let authors approve): the lead merges them after a self-review (see §7). Nobody else approves or merges.
10. **MUST** log every AI-tool use in `docs/AI_USAGE.md` (allowed for any code, see §10), and be able to explain every line you commit.

---

## 1. One-time setup (every member)

```bash
# 1. identity -- the e-mail MUST be verified on your GitHub account
git config --global user.name  "Your Full Name"
git config --global user.email "your-verified-email@example.com"

# 2. clone with the original code (submodules)
git clone --recursive https://github.com/nvhungus/co3net-ccnet-palmprint.git
cd co3net-ccnet-palmprint

# 3. environment (see README §3), then the local guards
pip install -r requirements.txt
pip install -e .
python -m pre_commit install --hook-type pre-commit --hook-type commit-msg
```

Always call the tools as `python -m pre_commit` / `python -m ruff` (not
`pre-commit` / `ruff` directly). On Windows 11, Smart App Control blocks the
unsigned `.exe` launchers that pip creates (error *"An Application Control
policy has blocked this file"*, WinError 4551); `python -m` avoids them. Use the
same Python/conda environment in which you installed `requirements.txt`.

`pre-commit` blocks, on your machine and before anything reaches GitHub:
commits on `main`, files > 2 MB, private keys, merge-conflict markers,
lint errors and badly formatted commit messages. **MUST NOT** bypass it
(`--no-verify` is forbidden).

After your first merged PR, open the commit on GitHub and check that **your
avatar** is shown. A grey avatar means the commit is not linked to you and
will not count as your work — fix `user.email` immediately and tell the lead.

## 2. Issues — every piece of work starts here

* Each task in `ASSIGNMENT.md` has exactly one Issue, created by the lead
  with the template **"Task"**: title `[<task ID>] <short title>`, assignee =
  owner, label = team (`shared`, `co3net`, `ccnet`) + type.
* Work not in `ASSIGNMENT.md` (e.g. a bug found in someone else's module):
  open an Issue with the template **"Bug"**, assign it to the **owner** of the
  code. Do not fix it yourself unless the owner agrees in the Issue.
* Move the Issue through the project board: `Todo → In progress → In review → Done`.

## 3. Ownership

* Every path has an owner (`ASSIGNMENT.md` §2). The **reviewer of every PR
  is the lead (M1)**; `.github/CODEOWNERS` makes GitHub request the lead
  automatically. The lead's own PRs are self-reviewed (§7).
* When a PR touches files owned by another member, the author also requests
  that owner's review; the owner answers with **Comment** (or **Request
  changes** if something is wrong). Their approval is still needed for
  interface changes (§5.3).
* You **MUST NOT** commit work that belongs to someone else's task, even to
  "help". Pair programming is allowed only with a
  `Co-authored-by: Name <email>` trailer in the commit message, and the
  task owner must be the one who commits.
* `third_party/` (official code) **MUST NOT** be edited. Needed changes go to
  `third_party/patches/*.patch` and are listed in `third_party/README.md`.
  Only the lead changes the pinned submodule commits.

## 4. Branches

* Always start from an up-to-date `main`:

  ```bash
  git switch main
  git pull
  git switch -c feat/12-co3net-coord-attention
  ```

* Format: `<type>/<issue-number>-<short-description>` — lowercase, digits and
  hyphens only.

  | Type | Use |
  |---|---|
  | `feat` | new functionality (model, loss, script) |
  | `fix` | bug fix |
  | `exp` | experiment configs and result summaries |
  | `docs` | documentation, mapping table, sign-off |
  | `test` | tests only |
  | `refactor` | restructuring without behaviour change |
  | `chore` | tooling, CI, dependencies, repo maintenance |

  Examples: `feat/12-co3net-coord-attention`, `docs/5-mapping-gabor-rows`,
  `exp/31-co3net-w2-sweep`, `fix/40-tongji-label-offset`.

* **One branch = one Issue = one PR.** Do not mix tasks.
* Keep branches short-lived (target ≤ 5 days). Push your branch at least
  once per working day so the work is visible and backed up.
* To get new changes from `main` into your branch, **merge** it (never rebase
  a pushed branch):

  ```bash
  git fetch origin
  git merge origin/main
  ```

* Branches are deleted automatically after the PR is merged. Start a new
  branch for the next task.

## 5. Writing and changing code

### 5.1 General
* Python 3.10, PEP 8, line length 100, enforced by `ruff` (config in `pyproject.toml`).
* Type hints on every public function; a docstring on every public function/class.
* Code that implements part of a paper **MUST** cite it in the docstring,
  e.g. `"""CCNet, Sec. III-B, Eq. (5)."""`, and the matching row of
  `docs/code_paper_mapping.md` **MUST** be updated in the same PR.
* **MUST NOT** hard-code paths, hyper-parameters or seeds — they come from `configs/*.yaml` or CLI arguments.
* **MUST NOT** leave debugging leftovers: commented-out code blocks, stray `print`, `breakpoint()`, unused imports.
* Notebooks (`*.ipynb`) are only for exploration, live in `notebooks/`, and are committed with outputs cleared. Library code never lives in a notebook.
* Every new dependency is added to `requirements.txt` in the same PR, with the reason in the PR description.

### 5.2 Tests
* New functions in `src/` come with a unit test in `tests/`. Bug fixes come with a test that fails before the fix.
* Tests **MUST NOT** need real biometric data or a GPU; use small synthetic tensors.

### 5.3 Changing existing code
* Change only what your Issue requires. No drive-by reformatting of other files.
* Changing a public interface (function signature, config key, model
  `forward` output) requires an Issue and approval from **every owner who
  uses it** (e.g. `models/__init__.py` needs M3 and M5).
* To undo a merged change, use `git revert <commit>` in a new PR — never delete history.

## 6. Commits

Format ([Conventional Commits](https://www.conventionalcommits.org/)):

```
<type>(<scope>): <subject>

<optional body: what and why, wrapped at 72 characters>

Refs #<issue>
```

* `type`: `feat`, `fix`, `exp`, `docs`, `test`, `refactor`, `chore`, `perf`.
* `scope`: one of `data`, `splits`, `gabor`, `co3net`, `ccnet`, `losses`,
  `train`, `matching`, `eval`, `metrics`, `demo`, `baseline`, `config`,
  `docs`, `mapping`, `assignment`, `ci`, `deps`, `repo`.
* `subject`: English, imperative mood, lowercase first letter, no final
  period, ≤ 72 characters in the whole first line.

Good:
```
feat(co3net): add coordinate attention block
fix(data): use zero-based palm ids for tongji
docs(mapping): fill rows 8-11 for losses
```
Rejected: `update`, `fix bug`, `wip`, `Final version`, `sửa code`.

Rules:
* One logical change per commit; commit often (several commits per working day is normal).
* Run `ruff check .` and `pytest` before committing.
* Check `git status` and `git diff --staged` before **every** commit; add files explicitly (`git add <file>`), avoid `git add .` unless you have checked the list.
* **MUST NOT** commit generated files (checkpoints, score files, `__pycache__`, W&B runs).

## 7. Pull Requests

1. Push your branch: `git push -u origin <branch>`.
2. Open a PR **into `main`** on GitHub. The template is filled in automatically — complete **every** item.
3. Title = the main commit format, e.g. `feat(co3net): add coordinate attention block`.
4. The description **MUST** contain `Closes #<issue>` (or `Refs #<issue>` if the task is not finished by this PR), the **Definition of Done copied from the issue** with the completed items ticked (every unticked item explained), and say whether AI tools were used.
5. Size: aim for ≤ 400 changed lines of code (docs excluded). Split bigger work into several PRs.
6. Requirements to merge (enforced by GitHub):
   * CI (`checks`) is green;
   * approved by the lead (M1); for the lead's own PRs, the self-review comment below instead;
   * all review conversations resolved;
   * branch up to date with `main`.
7. New commits after an approval dismiss the approval; the reviewer approves again.
8. Merge method: **"Create a merge commit"** only. The **lead** merges every PR once it is approved and CI is green. For the lead's own PRs the lead first ticks the whole checklist, re-runs the commands in "How it was tested" and adds the comment `Self-reviewed by the lead: <what was checked>`; then merges. If the lead is unavailable for more than 48 h, the deputy lead (M2) reviews and merges in the lead's place.

### Reviewer duties
* The lead reviews within **48 hours** of the request; if not possible, the deputy lead (M2) takes over.
* Other members asked for their opinion (file owners, team partner) answer within 48 hours with **Comment**; they do not approve, except for interface changes (§5.3).
* Pull the branch and run it locally when it touches code: `git fetch && git switch <branch> && pytest`.
* Check: correctness against the paper/mapping table, tests, no data/weights/secrets, rule compliance, readability.
* Use "Request changes" for any MUST violation. Approve only what you understand — you may be asked about it in the oral check.

## 8. Data, weights and secrets

**MUST NOT** be committed, ever:

| Forbidden | Where it goes instead |
|---|---|
| Palm images or any biometric data (`*.bmp`, `*.tif(f)`, dataset archives) | `data/` (git-ignored) on your own machine, downloaded by yourself from the official source (`data/README.md`); never shared or re-uploaded |
| Model weights (`*.pth`, `*.pt`, `*.ckpt`, `*.onnx`, `*.safetensors`) | `checkpoints/` (git-ignored) + shared Drive folder; link in README |
| API keys, tokens, passwords, `.env` | `.env` on your machine (git-ignored); `wandb login` |
| Demo frames / videos showing unblurred palms | `demo_outputs/` (git-ignored) |
| Non-public biometric data of any person (classmates included) | nowhere without written consent |

If you push something forbidden **by mistake**:
1. Tell the lead **immediately** (do not try to fix it with a force-push).
2. For a key/token: revoke it on the provider's website first.
3. The lead removes the file with a normal commit and, if biometric data
   reached GitHub, decides with the TA how to purge it. History rewriting is
   done only by the lead and only with the TA's agreement.

## 9. Experiments and results

* Every run is fully defined by a config file in `configs/` + a seed; the
  exact command is written in the PR or in the results README.
* Report mean ± std over seeds `0, 1, 2` for final numbers; seed `42` for development.
* Decision thresholds are chosen on the **val** split only, never on **test**.
* Only small outputs are committed in `results/<config>/seed<k>/`:
  `metrics.json`, CSV, ROC/DET plots.
* W&B run names: `<config>-seed<k>-<github-name>`.

## 10. AI tools

* Course rule for the final project (brief §7): AI tools may be used
  **without restriction**, also for core method code (Gabor layer, CO3Net,
  CCNet, losses, Fusion Code), **if every use is declared** and the group takes
  responsibility for the result. The stricter Seminar 2 rule (debugging and
  auxiliary code only) applied to the Seminar 2 work, which is submitted.
* Every use is logged in `docs/AI_USAGE.md` **in the same PR** (date, member,
  tool, what the AI wrote and what you changed, files) and ticked in the PR
  template. "Verified by" says how **you** checked it: tests run, comparison
  with the original code or the paper, numbers re-computed.
* The owner of the task is its author: you **MUST** read, run and understand
  every line you commit and be able to explain it in the oral check. A member
  who cannot explain their part loses completion rate (brief §7).
* **MUST NOT** commit code copied from the original CO3Net / CCNet
  repositories (they have no license). AI output that reproduces them is
  rewritten from the paper and `docs/code_paper_mapping.md`.
* **MUST NOT** give an AI tool biometric data (palm images, scores of real
  subjects) or the group's keys and tokens.

## 11. Releases

* The lead tags the commit submitted for each deliverable:
  `git tag -a seminar2 -m "Seminar 2 submission"` then `git push origin seminar2`
  (and `final` for the final project).
* No pushes to `main` in the last 2 hours before a deadline except the
  lead's README/status update.

## 12. Violations

| Violation | Consequence |
|---|---|
| Forbidden file pushed, history rewritten, commit under someone else's name | PR reverted, lead informs the team; recorded in `ASSIGNMENT.md` change log |
| Rule broken in a PR (format, missing tests, no Issue, …) | "Request changes"; not merged until fixed |
| Requested comment not given within 48 h twice | Noted in the contribution table |
| Task not delivered and no notice to the lead | Task re-assigned; contribution % adjusted at submission |

## 13. Cheat sheet

```bash
# start a task
git switch main && git pull
git switch -c feat/<issue>-<desc>

# work
python -m ruff check . && python -m pytest
git status
git add <files>
git commit                       # write the message in the required format
git push -u origin feat/<issue>-<desc>   # then open the PR on GitHub

# update your branch with main
git fetch origin && git merge origin/main

# after the PR is merged
git switch main && git pull
git branch -d feat/<issue>-<desc>

# check a PR locally before pushing (same check as CI)
python .github/scripts/check_pr.py --base origin/main
```
