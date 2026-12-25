"""Every paper the code names has its credit in the README."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PAPER = re.compile(r"(?:arxiv\.org/(?:abs|pdf)/|arxiv:?\s?)(\d{4}\.\d{5})", re.I)


def test_every_paper_named_in_the_code_is_credited():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    missing = {}
    for part in ("engine", "backend", "shared", "client", "core", "modules"):
        for path in (ROOT / part).rglob("*.py"):
            for number in PAPER.findall(path.read_text(encoding="utf-8")):
                if number not in readme:
                    missing.setdefault(number, str(path.relative_to(ROOT)))
    assert not missing
