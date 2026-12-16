"""Repository rule checks (see CONTRIBUTING.md). Used by CI and pre-commit.

Check a whole branch before pushing / in CI:

    python .github/scripts/check_pr.py --base origin/main

Check one commit message (pre-commit `commit-msg` hook):

    python .github/scripts/check_pr.py --commit-msg .git/COMMIT_EDITMSG

Exit code 0 = all rules satisfied, 1 = at least one violation.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import PurePosixPath

TYPES = ("feat", "fix", "exp", "docs", "test", "refactor", "chore", "perf")
BRANCH_TYPES = ("feat", "fix", "exp", "docs", "test", "refactor", "chore")
SCOPES = (
    "data",
    "splits",
    "gabor",
    "co3net",
    "ccnet",
    "losses",
    "train",
    "matching",
    "eval",
    "metrics",
    "demo",
    "baseline",
    "config",
    "docs",
    "mapping",
    "assignment",
    "ci",
    "deps",
    "repo",
)
MAX_SUBJECT = 72
MAX_FILE_BYTES = 2 * 1024 * 1024

BRANCH_RE = re.compile(rf"^({'|'.join(BRANCH_TYPES)})/[0-9]+-[a-z0-9]+(-[a-z0-9]+)*$")
COMMIT_RE = re.compile(rf"^({'|'.join(TYPES)})\(({'|'.join(SCOPES)})\): [a-z0-9`].*[^.\s]$")
EXEMPT_COMMIT_RE = re.compile(r'^(Merge (branch|pull request|remote-tracking branch) |Revert ")')

FORBIDDEN_EXT = {
    ".bmp",
    ".tif",
    ".tiff",  # raw palm images
    ".pth",
    ".pt",
    ".ckpt",
    ".onnx",
    ".safetensors",
    ".h5",  # weights
    ".npz",
    ".npy",
    ".mat",  # score / feature dumps
    ".zip",
    ".rar",
    ".7z",
    ".tar",
    ".gz",  # archives (datasets)
    ".env",
    ".key",
    ".pem",  # secrets
}
FORBIDDEN_DIRS = ("checkpoints/", "wandb/", "runs/", "demo_outputs/", "outputs/")
ALLOWED_IN_DATA = {"data/README.md"}
SUBMODULES = {"third_party/CO3Net", "third_party/CCNet"}

SECRET_PATTERNS = [
    (re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"), "private key"),
    (re.compile(r"\bgh[pousr]_[A-Za-z0-9]{30,}"), "GitHub token"),
    (re.compile(r"\bAKIA[0-9A-Z]{16}\b"), "AWS access key"),
    (re.compile(r"WANDB_API_KEY\s*[=:]\s*['\"]?[0-9a-f]{20,}"), "W&B API key"),
    (
        re.compile(r"(?i)(api[_-]?key|secret|token|password)\s*[=:]\s*['\"][^'\"\s]{16,}['\"]"),
        "hard-coded secret",
    ),
]


def git(*args: str) -> str:
    out = subprocess.run(["git", *args], capture_output=True, text=True, encoding="utf-8")
    if out.returncode != 0:
        sys.exit(f"git {' '.join(args)} failed:\n{out.stderr.strip()}")
    return out.stdout


# --------------------------------------------------------------------------- checks


def check_branch(name: str) -> list[str]:
    if BRANCH_RE.match(name):
        return []
    return [
        f"branch '{name}' does not match '<type>/<issue>-<short-description>' "
        f"with type in {BRANCH_TYPES} (e.g. feat/12-co3net-coord-attention)"
    ]


def check_subject(subject: str) -> list[str]:
    subject = subject.strip()
    if EXEMPT_COMMIT_RE.match(subject):
        return []
    errors = []
    if len(subject) > MAX_SUBJECT:
        errors.append(f"'{subject}': first line is {len(subject)} > {MAX_SUBJECT} characters")
    if not COMMIT_RE.match(subject):
        errors.append(
            f"'{subject}': expected '<type>(<scope>): <subject>' with type in {TYPES}, "
            f"scope in {SCOPES}, lowercase start, no final period"
        )
    return errors


def check_commit_msg_file(path: str) -> list[str]:
    with open(path, encoding="utf-8") as f:
        lines = [ln.rstrip("\n") for ln in f if not ln.startswith("#")]
    lines = [ln for ln in lines if ln.strip()] or [""]
    return check_subject(lines[0])


def check_paths(base: str, head: str) -> list[str]:
    errors = []
    changed = git("diff", "--name-only", "--diff-filter=ACMR", f"{base}...{head}").split()
    for path in changed:
        p = PurePosixPath(path)
        if path in SUBMODULES:
            continue  # submodule pointer; CODEOWNERS makes the lead review it
        if p.suffix.lower() in FORBIDDEN_EXT or p.name == ".env":
            errors.append(f"{path}: forbidden file type (data / weights / archive / secret)")
        if path.startswith("data/") and path not in ALLOWED_IN_DATA:
            errors.append(f"{path}: nothing except data/README.md may be committed under data/")
        if any(path.startswith(d) or f"/{d}" in path for d in FORBIDDEN_DIRS):
            errors.append(f"{path}: generated / output folder must not be committed")
        if path.startswith("third_party/") and not (
            path.startswith("third_party/patches/") or path == "third_party/README.md"
        ):
            errors.append(f"{path}: third_party/ is read-only (use third_party/patches/)")
        size = int(git("cat-file", "-s", f"{head}:{path}").strip())
        if size > MAX_FILE_BYTES:
            errors.append(f"{path}: {size / 1e6:.1f} MB > {MAX_FILE_BYTES / 1e6:.0f} MB limit")
    return errors


def check_secrets(base: str, head: str) -> list[str]:
    errors = []
    current = None
    for line in git("diff", "-U0", f"{base}...{head}").splitlines():
        if line.startswith("+++ "):
            current = line[6:] if line.startswith("+++ b/") else None
        elif line.startswith("+") and current and not current.endswith(".env.example"):
            for pattern, what in SECRET_PATTERNS:
                if pattern.search(line):
                    errors.append(f"{current}: possible {what} in added line")
    return errors


def check_commits(base: str, head: str) -> list[str]:
    errors = []
    for line in git("log", "--no-merges", "--format=%h %s", f"{base}..{head}").splitlines():
        sha, _, subject = line.partition(" ")
        errors += [f"commit {sha}: {e}" for e in check_subject(subject)]
    return errors


# --------------------------------------------------------------------------- main


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--commit-msg", metavar="FILE", help="check a single commit message file and exit"
    )
    ap.add_argument("--base", default="origin/main", help="target branch (default: origin/main)")
    ap.add_argument("--head", default="HEAD", help="tip of the branch to check (default: HEAD)")
    ap.add_argument("--branch", help="branch name (default: current branch)")
    args = ap.parse_args()

    if args.commit_msg:
        errors = check_commit_msg_file(args.commit_msg)
    else:
        branch = args.branch or git("rev-parse", "--abbrev-ref", "HEAD").strip()
        errors = (
            check_branch(branch)
            + check_commits(args.base, args.head)
            + check_paths(args.base, args.head)
            + check_secrets(args.base, args.head)
        )

    if errors:
        print("Rule violations (see CONTRIBUTING.md):", file=sys.stderr)
        for e in errors:
            print(f"  - {e}", file=sys.stderr)
        return 1
    print("All repository rules satisfied.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
