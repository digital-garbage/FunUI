"""What a saved pipeline must look like before anything reads it.

A pipeline is a list of slots, each naming a step and what feeds it. This checks the shape of a request that arrives
over HTTP, so a malformed one is refused with a reason instead of failing deep inside.
"""

from typing import Any, List


def is_link(value: Any) -> bool:
    """A reference to another slot's output: [slot id, output index]."""
    return (isinstance(value, (list, tuple)) and len(value) == 2
            and isinstance(value[0], str) and isinstance(value[1], int))


def shape_problems(slots: Any) -> List[str]:
    """Whether this is even a pipeline, before anything indexes into it.

    A payload arrives from HTTP, so "it parsed as JSON" is all that has been
    established. Reading slot["id"] off a string raised a TypeError and the
    route answered 500 in plain text -- which the app cannot turn into a reason
    to show, and a refusal nobody can read is the failure this file exists to
    avoid.

    Separate from build() so a caller can refuse a malformed REQUEST before
    reporting on an incomplete PIPELINE: those are different things and an app
    showing them together says the wrong thing about both.
    """
    if not isinstance(slots, (list, tuple)):
        return [f"a pipeline is a list of slots, not {type(slots).__name__}"]

    problems: List[str] = []
    for index, slot in enumerate(slots):
        where = f"slot {index}"
        if not isinstance(slot, dict):
            problems.append(f"{where} is {type(slot).__name__}, not an object")
            continue
        for key in ("id", "node"):
            value = slot.get(key)
            if not isinstance(value, str) or not value.strip():
                problems.append(f"{where} has no {key}")
        inputs = slot.get("inputs")
        if inputs is not None and not isinstance(inputs, dict):
            problems.append(f"{where}'s inputs must be an object, not {type(inputs).__name__}")
        # Core does not know what a group MEANS -- it is the pipeline's own way
        # of arranging itself, and any name is a valid one. It does know a name
        # is text: a number here becomes a card titled `5`, and two slots
        # grouped under `5` and `"5"` land in two cards reading the same.
        group = slot.get("group")
        if group is not None:
            if not isinstance(group, str):
                problems.append(f"{where}'s group must be a name, not {type(group).__name__}")
            elif not group.strip():
                problems.append(f"{where}'s group is blank; leave it out to leave the "
                                f"slot ungrouped")
        if slot.get("bypassed") is not None and not isinstance(slot["bypassed"], bool):
            problems.append(f"{where}'s bypassed must be true or false, not {type(slot['bypassed']).__name__}")
        problems.extend(_role_problems(slot.get("roles"), where))
        problems.extend(_optional_problems(slot.get("optional"), where))
    return problems


def _role_problems(roles: Any, where: str) -> List[str]:
    """A role says one of this slot's inputs belongs on the app's surface.

    Core knows nothing about what any of these NAMES mean -- which places exist
    is the app's business, and an input's meaning is the node's. It knows the
    shape: a place to put it and an input to put there, both named in text. A
    role naming a place nothing offers is simply not shown, the same as a module
    asking for a mount point nobody has.
    """
    if roles is None:
        return []
    if not isinstance(roles, list):
        return [f"{where}'s roles must be a list, not {type(roles).__name__}"]

    problems = []
    for index, role in enumerate(roles):
        at = f"{where} role {index}"
        if not isinstance(role, dict):
            problems.append(f"{at} is {type(role).__name__}, not an object")
            continue
        for key in ("at", "input"):
            value = role.get(key)
            if not isinstance(value, str) or not value.strip():
                problems.append(f"{at} has no {key}")
        label = role.get("label")
        if label is not None and not isinstance(label, str):
            problems.append(f"{at}'s label must be text, not {type(label).__name__}")
    return problems


def _optional_problems(optional: Any, where: str) -> List[str]:
    """`optional` marks a slot the pipeline can run without: {"pass": {"<output index>": "<input name>"}}. When the
    slot's node is not installed, whatever read output N reads that input of the slot instead."""
    if optional is None:
        return []
    passes = optional.get("pass") if isinstance(optional, dict) else None
    if not isinstance(passes, dict) or not passes or not all(
            isinstance(k, str) and k.isdigit() and isinstance(v, str) and v for k, v in passes.items()):
        return [f'{where}\'s optional must be {{"pass": {{"<output index>": "<input name>"}}}}']
    return []
