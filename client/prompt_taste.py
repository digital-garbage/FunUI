"""What the prompt taste modules (Taste prompt nudge, Taste slider) do on this computer: send the rated pooled prompts with the run."""

from . import learning

KIND = "prompt_taste"
NAME = "pooled"


def prepare(run):
    if run.taste is None:
        raise LookupError("off: set a Taste key first, it is what your ratings teach")
    packed = learning.pack_judge_rows(run.taste.rows(KIND), [NAME]).get(NAME)
    run.note(f"key {run.taste.key!r}{' (frozen)' if run.taste.frozen else ''}: {0 if packed is None else packed['r']['shape'][0]} rated prompt(s) sent")
    return {"rows": packed}, {}
