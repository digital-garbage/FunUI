"""Few-step on the run: the picked kind of adapter does the work; each kind keeps its own folder."""

from . import anyflow, pi_h3, ptd

_KINDS = {
    "pi_h3": (pi_h3.server.sample, {"adapter": "pi_adapter", "strength": "pi_strength", "sound_strength": "pi_sound_strength", "steps": "pi_steps"}),
    "ptd": (ptd.server.sample, {"adapter": "ptd_adapter"}),
    "anyflow": (anyflow.server.sample, {"adapter": "anyflow_adapter", "strength": "anyflow_strength"}),
}


def sample(run) -> None:
    mode = run.settings.get("mode", "pi_h3")
    if mode not in _KINDS:
        raise ValueError("Few-step's adapter kind is pi_h3, ptd or anyflow.")
    fn, names = _KINDS[mode]
    run.values["few_step"] = True                  # Two stages reads this: it splits the adapter's steps instead of using its own counts
    run.settings = {new: run.settings[old] for new, old in names.items() if old in run.settings}
    fn(run)


def release() -> None:
    """A request without this module: the parsed adapter files it kept between runs go from memory."""
    from .ptd import server as ptd
    from .anyflow import server as anyflow
    from .pi_h3 import server as pi_h3
    for part in (ptd, anyflow, pi_h3):
        part._kept.clear()
