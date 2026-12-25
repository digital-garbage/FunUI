"""Validating an announcement.

Everything here refuses rather than repairs. A module whose declaration is wrong
does not get a best-effort panel -- it does not load at all, and says why once.
That is the same rule the UI follows: absent, not approximate.
"""

import math
from typing import Any, Dict

from .contract import CATEGORIES, NUMERIC, STAGES, TYPES, UI_HINTS, ModuleSpec


class SchemaError(ValueError):
    """A declaration core will not accept."""


SCALARS = (str, int, float, bool)

# Content the UI renders as text. Anything non-scalar here would have to be
# interpreted to be displayed, and interpreting module-supplied content is the
# one thing the kit will not do.
TEXT_KEYS = ("label", "hint", "unit", "placeholder")


def _require_text(value: Any, where: str) -> None:
    if not isinstance(value, str):
        raise SchemaError(f"{where} must be a string; got {type(value).__name__}.")


def validate_setting(key: str, spec: Any, siblings: Dict[str, dict]) -> dict:
    where = f"setting {key!r}"
    if not isinstance(spec, dict):
        raise SchemaError(f"{where} must be a dict; got {type(spec).__name__}.")

    kind = spec.get("type")
    if kind not in TYPES:
        raise SchemaError(f"{where} has unknown type {kind!r}. Known: {', '.join(sorted(TYPES))}.")

    if "default" not in spec:
        # Without one there is no value for a headless run, and the panel would
        # have to invent a starting point that apply() never agreed to.
        raise SchemaError(f"{where} has no default.")

    for text_key in TEXT_KEYS:
        if text_key in spec:
            _require_text(spec[text_key], f"{where}'s {text_key}")

    hint = spec.get("ui")
    if hint is not None and hint not in UI_HINTS[kind]:
        raise SchemaError(
            f"{where} asks for ui {hint!r}, which is not available for a {kind}. "
            f"Allowed: {', '.join(UI_HINTS[kind])}."
        )

    if kind == "enum":
        _validate_enum(spec, where)
    elif kind in NUMERIC:
        _validate_numeric(spec, where, kind)
    elif kind == "bool":
        if not isinstance(spec["default"], bool):
            raise SchemaError(f"{where} is a bool but its default is {spec['default']!r}.")
    elif kind == "color":
        _validate_colour(spec["default"], where)
    else:
        if not isinstance(spec["default"], str):
            raise SchemaError(f"{where} is a {kind} but its default is not a string.")

    if "when" in spec:
        _validate_when(spec["when"], where, siblings, key)

    return spec


def _validate_enum(spec: dict, where: str) -> None:
    options = spec.get("options")
    if not isinstance(options, (list, tuple)) or not options:
        raise SchemaError(f"{where} is an enum with no options.")

    values = []
    for i, option in enumerate(options):
        if not isinstance(option, dict):
            raise SchemaError(f"{where} option {i} must be a dict with value and label.")
        if "value" not in option or "label" not in option:
            raise SchemaError(f"{where} option {i} needs both a value and a label.")
        if not isinstance(option["value"], SCALARS):
            raise SchemaError(f"{where} option {i}'s value must be a scalar.")
        _require_text(option["label"], f"{where} option {i}'s label")
        values.append(option["value"])

    if len(set(values)) != len(values):
        raise SchemaError(f"{where} has duplicate option values.")
    if spec["default"] not in values:
        raise SchemaError(f"{where}'s default {spec['default']!r} is not one of its options.")
    # {old value: current option}: an option that was removed, mapped forward when saved settings are read.
    for old, new in (spec.get("renamed_options") or {}).items():
        if old in values or new not in values:
            raise SchemaError(f"{where}'s renamed_options {old!r} -> {new!r} must map a removed value to a current option.")


# Accepted as #rgb, #rrggbb or #rrggbbaa. One spelling in, one spelling out --
# a module that has to guess whether it was handed "red", "#f00" or "255,0,0"
# will guess wrong somewhere.
_HEX = frozenset("0123456789abcdefABCDEF")


def _validate_colour(value, where: str) -> None:
    if not isinstance(value, str) or not value.startswith("#"):
        raise SchemaError(f"{where} is a colour and must be a hex string like '#ff8800'; got {value!r}.")
    digits = value[1:]
    if len(digits) not in (3, 6, 8) or any(c not in _HEX for c in digits):
        raise SchemaError(f"{where} is not a valid hex colour: {value!r}.")


def _validate_numeric(spec: dict, where: str, kind: str) -> None:
    default = spec["default"]
    if isinstance(default, bool) or not isinstance(default, (int, float)):
        raise SchemaError(f"{where} is a {kind} but its default is {default!r}.")
    if kind == "int" and not isinstance(default, int):
        raise SchemaError(f"{where} is an int but its default is a float.")
    # The same check the OVERRIDE path makes, on the door nobody was watching.
    # A caller-supplied NaN was refused while a module's own NaN default sailed
    # through -- and a default is the value MOST runs use, because a setting
    # nobody touches never reaches the override check at all.
    if not math.isfinite(default):
        raise SchemaError(f"{where}'s default must be a finite number, got {default!r}.")

    low, high = spec.get("min"), spec.get("max")
    for name, bound in (("min", low), ("max", high)):
        if bound is not None and (isinstance(bound, bool) or not isinstance(bound, (int, float))):
            raise SchemaError(f"{where}'s {name} must be a number.")
        if bound is not None and not math.isfinite(bound):
            raise SchemaError(f"{where}'s {name} must be a finite number, got {bound!r}.")
    if low is not None and high is not None and low > high:
        raise SchemaError(f"{where} has min {low} above max {high}.")
    if low is not None and default < low:
        raise SchemaError(f"{where}'s default {default} is below its min {low}.")
    if high is not None and default > high:
        raise SchemaError(f"{where}'s default {default} is above its max {high}.")

    step = spec.get("step")
    if step is not None and (isinstance(step, bool) or not isinstance(step, (int, float)) or step <= 0):
        raise SchemaError(f"{where}'s step must be a positive number.")


def _validate_when(when: Any, where: str, siblings: Dict[str, dict], key: str) -> None:
    if not isinstance(when, dict) or not when:
        raise SchemaError(f"{where}'s when must be a non-empty dict of sibling conditions.")
    for other, expected in when.items():
        if other == key:
            raise SchemaError(f"{where}'s when refers to itself.")
        if other not in siblings:
            # A condition on a key that does not exist is always false, so the
            # row would simply never appear -- a typo that reads as a decision.
            raise SchemaError(f"{where}'s when refers to {other!r}, which this module does not declare.")
        if not isinstance(expected, SCALARS) and not isinstance(expected, (list, tuple)):
            raise SchemaError(f"{where}'s when value for {other!r} must be a scalar or a list.")
        options = siblings[other].get("options") if isinstance(siblings[other], dict) else None
        if isinstance(options, (list, tuple)):
            allowed = [o.get("value") for o in options if isinstance(o, dict)]
            for value in expected if isinstance(expected, (list, tuple)) else [expected]:
                if value not in allowed:            # a value the setting can never hold: the condition is never true
                    raise SchemaError(f"{where}'s when value {value!r} for {other!r} is not one of its options.")


def validate_traits(value: Any, module_id: str):
    """A module's trait provider: callable(model) -> iterable of trait names."""
    if value is None:
        return None
    if not callable(value):
        raise SchemaError(
            f"module {module_id!r}'s traits must be a callable(model), got "
            f"{type(value).__name__}."
        )
    return value


def validate_provides(value: Any, module_id: str) -> dict:
    """Named capabilities: {name: callable}."""
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise SchemaError(
            f"module {module_id!r}'s provides must be a dict of name -> callable; "
            f"got {type(value).__name__}.")
    for name, fn in value.items():
        if not isinstance(name, str) or not name.strip():
            raise SchemaError(f"module {module_id!r} provides a capability with no name.")
        if not callable(fn):
            raise SchemaError(
                f"module {module_id!r}'s {name!r} capability is not callable.")
    return dict(value)


def validate(announcement: Dict[str, Any], source: str = "") -> ModuleSpec:
    """A validated ModuleSpec, or SchemaError naming what is wrong."""
    for required in ("id", "title"):
        value = announcement.get(required)
        if not isinstance(value, str) or not value.strip():
            raise SchemaError(f"module {source or '?'} has no {required}.")

    # A mount point is only meaningful for a module with something to render.
    # A loader or a node-only module has no panel, and forcing it to name a
    # region would make it invent one -- which then shows up as "hidden", i.e.
    # a module reported as broken for having nothing to show.
    mount = announcement.get("mount")
    renders = bool(announcement.get("settings"))
    if renders and (not isinstance(mount, str) or not mount.strip()):
        raise SchemaError(
            f"module {announcement.get('id') or source or '?'} has settings to render "
            f"but no mount."
        )
    if mount is not None and not isinstance(mount, str):
        raise SchemaError(f"module {announcement.get('id')!r}'s mount must be a string.")

    stage = announcement.get("stage", "sampling")
    if stage not in STAGES:
        raise SchemaError(f"module {announcement['id']!r} has unknown stage {stage!r}. Known: {', '.join(STAGES)}.")

    # Unlike stage, empty is valid here -- most modules have no reason to name a
    # category until something actually groups by it, and "uncategorised" is a
    # real, displayable bucket rather than a refusal.
    category = announcement.get("category") or ""
    if category and category not in CATEGORIES:
        raise SchemaError(
            f"module {announcement['id']!r} has unknown category {category!r}. "
            f"Known: {', '.join(sorted(CATEGORIES))}."
        )

    status = announcement.get("status", "experimental")
    if status not in ("proven", "experimental"):
        raise SchemaError(f"module {announcement['id']!r} has unknown status {status!r}.")

    raw = announcement.get("settings") or {}
    if not isinstance(raw, dict):
        raise SchemaError(f"module {announcement['id']!r} has a non-dict settings block.")
    settings = {key: validate_setting(key, spec, raw) for key, spec in raw.items()}

    def _ids(name: str) -> list:
        value = announcement.get(name)
        if value is None:
            return []
        if isinstance(value, str) or not isinstance(value, (list, tuple)):
            raise SchemaError(f"module {announcement['id']!r}'s {name} must be a list.")
        for item in value:
            if not isinstance(item, str):
                raise SchemaError(f"module {announcement['id']!r}'s {name} must contain strings.")
        return list(value)

    uses_when = announcement.get("uses_when")
    if uses_when is not None:
        _validate_when(uses_when, f"module {announcement['id']!r}'s uses_when", raw, "")

    return ModuleSpec(
        traits=validate_traits(announcement.get("traits"), announcement["id"]),
        provides=validate_provides(announcement.get("provides"), announcement["id"]),
        id=announcement["id"],
        title=announcement["title"],
        mount=announcement.get("mount") or "",
        settings=settings,
        requires=_ids("requires"),
        uses=_ids("uses"),
        uses_when=dict(uses_when or {}),
        roles=_ids("roles"),
        hooks=_ids("hooks"),
        after=_ids("after"),
        before=_ids("before"),
        stage=stage,
        category=category,
        status=status,
        source=source,
    )
