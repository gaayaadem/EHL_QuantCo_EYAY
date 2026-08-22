"""Claim-data leak guard.

Organiser rule (2026-08-22): claim data (invoice PDFs, policies, descriptions,
photos) must never be committed to a public repo, on pain of ranking penalties.

`.gitignore` is necessary but not sufficient - it does nothing about files
already tracked, already staged, or written to a path we did not anticipate.
This module scans the working tree and the git index for claim-data
fingerprints and fails loudly.

    python -m c2f.guard          # scan, exit 1 on any finding
    python -m c2f.guard --fix    # additionally `git rm --cached` anything found
"""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

from c2f import config

# Filenames that come out of a case archive, per GAME_DESCRIPTION.md.
CASE_MEMBERS = {"policy.txt", "description.txt", "invoices.pdf", "photo.jpg", "images.png"}

# Content fingerprints: German policy/invoice boilerplate. Cheap substring scan.
TEXT_FINGERPRINTS = (
    "Versicherungsbedingungen",
    "Allgemeine Bedingungen",
    "Selbstbehalt",
    "Leitungswasser",
    "Schadennummer",
    "Rechnungsnummer",
    "Mehrwertsteuer",
    "Nettobetrag",
)

SAFE_SUFFIXES = {".py", ".md", ".toml", ".lock", ".gitignore", ".yml", ".yaml", ".cfg"}
# The published handout legitimately quotes some of the above vocabulary.
ALLOWLIST = {"GAME_DESCRIPTION.md", "API_HANDBOOK.md", "SPEC.md", "DECISIONS.md", "guard.py"}


def _git(*args: str) -> tuple[int, str]:
    try:
        p = subprocess.run(
            ["git", *args], cwd=config.ROOT, capture_output=True, text=True, timeout=30
        )
        return p.returncode, p.stdout
    except (OSError, subprocess.SubprocessError):
        return 1, ""


def tracked_files() -> list[str]:
    rc, out = _git("ls-files")
    return out.splitlines() if rc == 0 else []


def scan_tracked() -> list[str]:
    """Claim data that git is actually tracking. The dangerous case."""
    findings = []
    for rel in tracked_files():
        name = Path(rel).name
        if name in ALLOWLIST:
            continue
        if name in CASE_MEMBERS:
            findings.append(f"TRACKED case file: {rel}")
            continue
        if rel.startswith("cases/"):
            findings.append(f"TRACKED under cases/: {rel}")
            continue
        p = config.ROOT / rel
        if p.suffix.lower() in {".pdf", ".jpg", ".jpeg", ".png"}:
            findings.append(f"TRACKED binary that may be claim data: {rel}")
            continue
        if p.suffix.lower() in SAFE_SUFFIXES or not p.exists():
            continue
        try:
            head = p.read_text(encoding="utf-8", errors="ignore")[:20000]
        except OSError:
            continue
        hits = [f for f in TEXT_FINGERPRINTS if f in head]
        if len(hits) >= 2:
            findings.append(f"TRACKED file contains claim-data text {hits[:3]}: {rel}")
    return findings


#: Credential shapes that must never appear in a tracked file. The team key was
#: hardcoded into starter_script.py and pushed to a public repo during this
#: build, so this check is not hypothetical.
SECRET_PATTERNS = (
    ("OpenAI key", re.compile(r"sk-(proj-)?[A-Za-z0-9_\-]{20,}")),
    ("team API key (uuid)", re.compile(
        r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b")),
)


def scan_secrets() -> list[str]:
    """Credentials in tracked files, and in git history.

    This module is skipped: it necessarily contains the detection patterns
    themselves, which would otherwise match and report a permanent false
    positive that trains people to ignore the guard.
    """
    findings = []
    for rel in tracked_files():
        if Path(rel).name == "guard.py":
            continue
        p = config.ROOT / rel
        if not p.exists() or p.suffix.lower() in {".pdf", ".jpg", ".png", ".lock"}:
            continue
        try:
            text = p.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        for label, pat in SECRET_PATTERNS:
            if pat.search(text):
                findings.append(f"SECRET ({label}) in tracked file: {rel}")

    # Look for a real key body (prefix + plausible payload), not the bare prefix
    # which appears in this file's own regex.
    rc, out = _git("log", "--all", "-G", r"sk-proj-[A-Za-z0-9_-]{20,}", "--oneline")
    if rc == 0 and out.strip():
        hits = [ln for ln in out.strip().splitlines()]
        findings.append(
            f"SECRET (OpenAI key) may appear in git HISTORY: {hits[0]} "
            f"({len(hits)} commit(s)) - verify with: git log -p -G 'sk-proj-[A-Za-z0-9_-]{{20,}}'"
        )
    return findings


def scan_untracked_but_unignored() -> list[str]:
    """Claim data sitting in the tree that .gitignore is NOT covering."""
    rc, out = _git("status", "--porcelain", "--untracked-files=all")
    if rc != 0:
        return []
    findings = []
    for line in out.splitlines():
        rel = line[3:].strip().strip('"')
        name = Path(rel).name
        if name in ALLOWLIST:
            continue
        if name in CASE_MEMBERS or rel.startswith("cases/"):
            findings.append(f"NOT IGNORED (would be committable): {rel}")
    return findings


def main(argv: list[str]) -> int:
    if _git("rev-parse", "--git-dir")[0] != 0:
        print("guard: not a git repository yet - nothing tracked, nothing at risk.")
        print("guard: .gitignore is in place for when you run `git init`.")
        return 0

    findings = scan_tracked() + scan_untracked_but_unignored() + scan_secrets()
    if not findings:
        print("guard: OK - no claim data tracked or committable.")
        return 0

    print("guard: CLAIM DATA AT RISK\n")
    for f in findings:
        print("  !", f)

    if "--fix" in argv:
        print("\nguard: untracking...")
        for f in findings:
            if f.startswith("TRACKED"):
                rel = f.split(": ", 1)[1]
                _git("rm", "--cached", "--", rel)
                print("  git rm --cached", rel)
        print("guard: re-run to confirm, then commit the removal.")
    else:
        print("\nRun `python -m c2f.guard --fix` to untrack these,")
        print("or add them to .gitignore. Do NOT commit until this is clean.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
