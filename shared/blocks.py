"""Block lists and the Block map, for feature modules that act on chosen blocks (no torch here)."""


def parse_blocks(spec, n_blocks: int):
    """"40" | "38-42" | "10,40,44" | "" -> (sorted indices, [problems]).

    Out-of-range and unparseable entries are reported, not silently dropped: a typo that turns a setting into a
    no-op is exactly the inert knob this project refuses to ship, so the caller says what was ignored.
    """
    out, problems = set(), []
    for part in str(spec or "").replace(" ", "").split(","):
        if not part:
            continue
        try:
            if "-" in part[1:]:
                a, b = part.split("-", 1)
                lo, hi = sorted((int(a), int(b)))
            else:
                lo = hi = int(part)
        except ValueError:
            problems.append(f"{part!r} is not a block number or range")
            continue
        out |= set(range(max(lo, 0), min(hi, n_blocks - 1) + 1))        # clamped first: "1-99999999" must not build a set that large
        if lo < 0 or hi >= n_blocks:
            problems.append(f"{part!r} reaches past this model's blocks 0-{n_blocks - 1}")
    return sorted(out), problems


def ranges(blocks) -> str:
    """[2, 3, 4, 9] -> "2-4,9"."""
    out, start = [], None
    for i, b in enumerate(blocks):
        if start is None:
            start = b
        if i + 1 == len(blocks) or blocks[i + 1] != b + 1:
            out.append(str(start) if start == b else f"{start}-{b}")
            start = None
    return ",".join(out)


def video_rows(payload):
    """(first row, end row) of the target picture in the model's packed sequence, or None when the model does not say."""
    layout = (payload or {}).get("layout") if isinstance(payload, dict) else None
    try:
        return next((int(a), int(b)) for a, b, kind in layout.segments if kind == "video")
    except (AttributeError, StopIteration, TypeError, ValueError):
        return None


def block_count(model) -> int:
    for part in ("denoiser", "transformer", "dit"):
        blocks = getattr(getattr(model, part, None), "blocks", None)
        if blocks is not None:
            return len(blocks)
    return 0


def mapped(state, kind: str, block: int, value: float, blocks) -> float:
    """`value` (a change from neutral) for `block`, spread by the saved Block map of this model; as given with none, a flat one or a bad one."""
    view = getattr(state, "block_map", None)
    if view is None:
        return float(value)
    frac = state.step / max(1, state.steps - 1)
    try:
        got = float(view.adjust(kind, block, frac, blocks, value))
    except Exception:                                   # noqa: BLE001 -- a bad map never costs the picture
        return float(value)
    return got if got == got and abs(got) != float("inf") else float(value)
