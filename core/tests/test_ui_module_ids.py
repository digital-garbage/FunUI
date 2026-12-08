"""The UI names backend modules by id (`modules: [...]`, TAB_MODULE, hasModule("...")). A rename on the Python side would
hide a feature silently, so every id the UI names must be a module that exists."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _ids():
    """Every module the app can answer for: the engine's modules, and the ids the client and backend serve under /api/m/."""
    ids = {p.name for p in (ROOT / "engine" / "modules").iterdir() if p.is_dir() and not p.name.startswith("_")}
    for folder in ("client", "backend", "modules"):
        for p in (ROOT / folder).rglob("*.py"):
            if "tests" not in p.parts:
                ids |= set(re.findall(r'/api/m/([a-z0-9_]+)', p.read_text()))
    return ids


# Named by the UI but with no module on this branch (the ComfyUI-era pack that held them is gone; LTX modules return later).
# Do not add to this list: a new name here means the UI points at nothing.
NOT_ON_THIS_BRANCH = {"conditioning_prompt_enhancer", "conditioning_shot_camera", "loader_diffusion_model", "temporal_style", "guide_frames"}


def test_every_module_id_the_ui_names_exists():
    named = {}
    for p in (ROOT / "app" / "ui").rglob("*.js"):
        if p.name.endswith(".test.js"):
            continue
        t = p.read_text()
        for m in re.finditer(r'\bmodules:\s*\[([^\]]*)\]', t):
            for i in re.findall(r'"([a-z0-9_]+)"', m.group(1)):
                named.setdefault(i, p)
        for m in re.finditer(r'hasModule\("([a-z0-9_]+)"\)', t):
            named.setdefault(m.group(1), p)
        for m in re.finditer(r'/api/m/([a-z0-9_]+)/', t):
            named.setdefault(m.group(1), p)
        for m in re.finditer(r'TAB_MODULE\s*=\s*\{([^}]*)\}', t):
            for i in re.findall(r':\s*"([a-z0-9_]+)"', m.group(1)):
                named.setdefault(i, p)
    assert named, "found no module ids in the UI: the pattern broke"
    missing = {i: str(p.relative_to(ROOT)) for i, p in named.items() if i not in _ids() | NOT_ON_THIS_BRANCH}
    assert not missing, f"the UI names modules that do not exist: {missing}"
