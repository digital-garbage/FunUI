"""The late-step gate learning features share (no torch here)."""


def late_half(step: int, steps: int, ahead: int = 0) -> float:
    """0 over the first half of the steps, then rising in a straight line, by step POSITION so it holds on any schedule.
    It reaches (n-2)/n on the last of n steps and never opens on a two-step run."""
    return max(0.0, 2.0 * (step + ahead) / max(1, steps) - 1.0)
