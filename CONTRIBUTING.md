# Contributing (team rules)

The course grades the repository at the **last commit before the deadline**
and compares the commit history with the task-assignment table. So:

1. **Commit from your own GitHub account.** Never commit or push on behalf
   of someone else.
2. **Never rewrite history** on `main` (no `push --force`, no rebasing
   pushed commits). `main` is protected.
3. **Never commit** biometric images, model weights (`*.pth`, `*.pt`,
   `*.ckpt`), or secrets (`.env`, API keys). `.gitignore` blocks the common
   cases — still check `git status` before every commit.

## One-time setup on your machine

```bash
git config --global user.name  "Your Name"
git config --global user.email "the-email-verified-on-your-GitHub-account"

git clone --recursive https://github.com/<org>/co3net-ccnet-palmprint.git
```

After your first push, open the commit on GitHub and check that **your
avatar** appears next to it. If it shows a grey icon, the e-mail above is
not linked to your account and the commit will not count for you.

## Daily workflow

```bash
git switch main
git pull
git switch -c feat/<short-topic>      # e.g. feat/co3net-model

# ... edit, test ...
pytest
git status                            # make sure no data / weights / .env
git add <files>
git commit -m "Add coordinate attention module for CO3Net"
git push -u origin feat/<short-topic>
```

Then open a **Pull Request** into `main` on GitHub, ask one teammate to
review, and merge with **"Create a merge commit"**.

## Branch names

| Prefix | Use |
|---|---|
| `feat/` | new code (model, loss, script) |
| `fix/` | bug fix |
| `exp/` | experiment configs / result summaries |
| `docs/` | README, mapping table, notes |

## Commit messages

- Imperative mood, ≤ 72 characters in the first line:
  `Add EER computation`, `Fix label offset in Tongji loader`.
- One logical change per commit; avoid giant "update" commits.

## Code style

- Python 3.10, PEP 8, type hints on public functions.
- Every function that implements part of a paper gets a docstring citing
  the paper section / equation, e.g. `"""CCNet Sec. III-B, Eq. (5)."""`.
- New utilities come with a test in `tests/`.
- Use AI tools only for debugging and auxiliary code, and record each use
  in the AI-usage table of the report appendix.
