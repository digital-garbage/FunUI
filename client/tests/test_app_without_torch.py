"""The app on its own has no torch: the preview and clip tools must still load."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_the_preview_tools_load_without_torch():
    code = ("import sys\nsys.modules['torch'] = None\n"            # an import of torch now raises ImportError, as on a machine without it
            "from modules.output.render import routes\nprint('ok')")
    done = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert done.returncode == 0 and "ok" in done.stdout, done.stderr[-800:]
