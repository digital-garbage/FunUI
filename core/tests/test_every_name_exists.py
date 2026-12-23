"""A name a function uses but nobody defined fails only when that line runs, often in the one case nobody tried."""

import builtins
import symtable
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
KNOWN = set(dir(builtins)) | {"__file__", "__name__", "__doc__", "__path__", "__spec__", "__package__", "__class__"}


def _undefined(source: str, name: str) -> list:
    top = symtable.symtable(source, name, "exec")
    made, used = set(), []

    def walk(table):
        for s in table.get_symbols():
            if table is top and (s.is_assigned() or s.is_imported() or s.is_namespace()) or s.is_declared_global() and s.is_assigned():
                made.add(s.get_name())
            if s.is_global() and s.is_referenced() or table is top and s.is_referenced():
                used.append((s.get_name(), table.get_lineno()))
        for child in table.get_children():
            walk(child)
    walk(top)
    return sorted({(n, line) for n, line in used if n not in made and n not in KNOWN})


def test_the_check_sees_a_name_nobody_defined():
    assert _undefined("import os as system\ndef f():\n    return os.sep + system.sep\n", "x") == [("os", 2)]
    assert _undefined("from a import b\nclass C:\n    d = 1\n    def f(self, e=b):\n        return [g for g in e] + [C, len]\n", "x") == []


def test_every_name_used_in_the_app_is_defined():
    bad = []
    for folder in ("app", "backend", "client", "core", "engine", "modules", "shared"):
        for path in (ROOT / folder).rglob("*.py"):
            if "node_modules" in path.parts or " import *" in (source := path.read_text(encoding="utf-8")):
                continue
            bad += [f"{path.relative_to(ROOT)}: {name} (in the function at line {line})" for name, line in _undefined(source, str(path))]
    assert not bad, "\n".join(bad)
