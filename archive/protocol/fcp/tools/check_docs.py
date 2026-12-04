"""Lightweight Markdown QA: table column counts and local link targets."""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LINK = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")


def check_tables(path: Path) -> list[str]:
    errors: list[str] = []
    lines = path.read_text(encoding="utf-8").splitlines()
    block: list[tuple[int, str]] = []

    def flush() -> None:
        nonlocal block
        if len(block) >= 2:
            counts = [line.count("|") for _, line in block]
            if len(set(counts)) > 1:
                errors.append(f"{path.name}:{block[0][0]} table columns {counts}")
        block = []

    for no, line in enumerate(lines, 1):
        if line.strip().startswith("|") and line.strip().endswith("|"):
            block.append((no, line))
        else:
            flush()
    flush()
    return errors


def check_links(path: Path) -> list[str]:
    errors: list[str] = []
    for m in LINK.finditer(path.read_text(encoding="utf-8")):
        target = m.group(1).split("#", 1)[0].strip()
        if not target or target.startswith(("http://", "https://", "mailto:")):
            continue
        resolved = (path.parent / target).resolve()
        if not resolved.exists():
            errors.append(f"{path.name}: missing target {target}")
    return errors


def main() -> int:
    problems: list[str] = []
    for md in sorted(ROOT.rglob("*.md")):
        problems += check_tables(md)
        problems += check_links(md)
    if problems:
        print("\n".join(problems))
        return 1
    print("markdown checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
