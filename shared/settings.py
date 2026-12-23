"""Module settings: what a valid declaration looks like, and checking live values against it.

Every setting a module declares means what its declaration says. This file logs nothing:
`check_values` returns its notes, and the caller decides where they are said.
"""

import math
from typing import Any, Dict, List, Tuple

# Closed set. A type outside it has no renderer and no validation. A setting is a
# PREFERENCE; data such as a picture or a mask travels as a job input, not here.
TYPES = frozenset({"bool", "int", "float", "enum", "text", "multiline", "path", "color", "model"})

# A "model" setting picks one model file of a kind the server lists. Its value is the file's sha256, or "" for none,
# so a frozen job names the exact file whatever it is called on the server.
MODEL_KINDS = frozenset({"checkpoint", "denoiser", "text_encoder", "vae", "lora", "upscaler", "corrector", "pi_adapter", "ptd_adapter", "veda_predictor", "spark_adapter"})

NUMERIC = frozenset({"int", "float"})

# Which renderers each type allows, first being the default.
UI_HINTS: Dict[str, List[str]] = {
    "bool": ["checkboxRow", "toggle", "toggleButton"],
    "int": ["number", "slider", "stepper", "macroSlider"],
    "float": ["number", "slider", "stepper", "macroSlider"],
    "enum": ["select", "segmented", "radioGroup", "filterList", "wheel"],
    "text": ["input", "search"],
    "multiline": ["textarea", "autoTextarea"],
    "path": ["filterList"],
    "color": ["swatch"],
    "model": ["select", "filterList"],
}


def defaults(settings: Dict[str, dict]) -> Dict[str, Any]:
    """The values a run gets for settings nobody touched."""
    return {key: spec["default"] for key, spec in settings.items()}


class SchemaError(ValueError):
    """A declaration core will not accept."""


SCALARS = (str, int, float, bool)

# Content the UI renders as text. Anything non-scalar here would have to be
# interpreted to be displayed, and interpreting module-supplied content is the
# one thing the kit will not do.
TEXT_KEYS = ("label", "hint", "unit", "placeholder", "on_label", "off_label")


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
    elif kind == "model":
        if spec.get("kind") not in MODEL_KINDS:
            raise SchemaError(f"{where} picks a model file and must say which kind: one of {', '.join(sorted(MODEL_KINDS))}.")
        if spec["default"] != "":
            raise SchemaError(f"{where} picks a model file; its default must be \"\" (none), since no file is on every server.")
        if "fits" in spec and (not isinstance(spec["fits"], str) or ":" not in spec["fits"]):
            raise SchemaError(f"{where}: fits names the model and the part the file must be made for, such as h3:video_vae.")
        if "optional" in spec and not isinstance(spec["optional"], bool):
            raise SchemaError(f"{where}: optional must be true or false.")
    else:
        if not isinstance(spec["default"], str):
            raise SchemaError(f"{where} is a {kind} but its default is not a string.")

    if "required" in spec and (kind not in ("text", "path") or not isinstance(spec["required"], str) or not spec["required"]):
        raise SchemaError(f"{where}: required is, for a text or a path, the sentence said when it is empty.")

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


def check_values(module_id: str, settings: Dict[str, dict], values: Any,
                 keep_bad: bool = False) -> Tuple[Dict[str, Any], List[str], List[str]]:
    """One module's live values, checked against its own declaration.

    Returns (values, problems, notes). Anything missing falls back to the declared
    default, so a partial payload is fine; anything WRONG is reported rather than
    coerced.

    `keep_bad` is full control: the problem is still reported, but the value is
    passed through instead of being replaced by the default. Reporting a
    complaint and then quietly using the default would be the worst of both --
    the user asked for 999 and would get 0.4 with a warning about 999.

    A key NO module declares is never kept, whatever the setting: nothing reads
    it, so keeping it cannot honour the request, only disguise the typo.
    """
    problems: List[str] = []
    notes: List[str] = []
    if values is None:
        return defaults(settings), problems, notes
    if not isinstance(values, dict):
        return defaults(settings), [f"{module_id}: settings must be an object, got {type(values).__name__}."], notes

    clean = defaults(settings)
    for key, value in values.items():
        declared = settings.get(key)
        if declared is None:
            # A key nobody declares is a leftover (a setting that was removed or renamed) or a typo. Refusing the run would
            # break every project saved before the change, so it is skipped -- and said, once per run.
            notes.append(f"{module_id}: saved setting {key!r} ignored: this module has no such setting")
            continue
        if isinstance(value, str):
            value = (declared.get("renamed_options") or {}).get(value, value)
            if declared["type"] == "enum":
                # A choice typed or saved as text for an option declared as a number ("2" for 2) is that option.
                value = next((o["value"] for o in declared["options"] if not isinstance(o["value"], str) and str(o["value"]) == value), value)
        problem = _value_problem(declared, key, value, module_id)
        if problem and declared.get("keep_missing") and declared["type"] == "enum" and isinstance(value, str) and value:
            # The list is read from a folder or the media bin and the saved choice is gone from it: the module has its own
            # answer for a missing file (it says so in the Log and carries on), so the run is not refused.
            notes.append(f"{module_id}: {declared.get('label', key)} {value!r} is no longer in the list (removed?)")
            clean[key] = value
            continue
        if problem and not _applies(declared, {**defaults(settings), **values}):
            continue                    # a setting that is hidden by another one's choice cannot act, so it cannot stop the run: its default stands
        if problem and declared["type"] == "enum" and not keep_bad:
            # A saved choice that is no longer among the options (the option was removed or renamed) never stops a run:
            # the setting uses its default, and the Log says which value was replaced. Other wrong values (a typed
            # number out of range, the wrong kind of value) are still refused: those were asked for, not left behind.
            notes.append(f"{module_id}: {declared.get('label', key)} {value!r} is no longer an option; its default ({defaults(settings).get(key)!r}) is used")
            continue
        if problem:
            problems.append(problem)
            if not keep_bad:
                continue
        clean[key] = value
    return clean, problems, notes


def _applies(declared: dict, merged: dict) -> bool:
    """Whether a setting's `when` holds with these values (a setting with none always applies)."""
    return all(merged.get(other) in (expected if isinstance(expected, list) else [expected])
               for other, expected in (declared.get("when") or {}).items())


def _value_problem(declared: dict, key: str, value: Any, module_id: str):
    kind = declared["type"]
    where = f"{module_id}.{key}"

    if kind == "bool":
        if not isinstance(value, bool):
            return f"{where} is a bool, got {value!r}."
        return None

    if kind == "enum":
        allowed = [option["value"] for option in declared["options"]]
        if value not in allowed:
            return f"{where} must be one of {allowed}, got {value!r}."
        return None

    if kind == "model":
        if value != "" and not (isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)):
            return f"{where} must name a model file by its sha256, or be empty; got {value!r}."
        return None

    if kind == "color":
        try:
            _validate_colour(value, where)
        except SchemaError as exc:
            return str(exc)
        return None

    if kind in NUMERIC:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return f"{where} is a {kind}, got {value!r}."
        # NaN and the infinities compare False against BOTH bounds, so a range
        # check alone lets them through -- and json.loads accepts all three by
        # default. A NaN strength reaches sampling and poisons it silently.
        if not math.isfinite(value):
            return f"{where} must be a finite number, got {value!r}."
        if kind == "int" and not isinstance(value, int):
            return f"{where} is an int, got {value!r}."
        low, high = declared.get("min"), declared.get("max")
        if low is not None and value < low:
            return f"{where} is below its minimum {low}: {value}."
        if high is not None and value > high:
            return f"{where} is above its maximum {high}: {value}."
        return None

    if not isinstance(value, str):
        return f"{where} is a {kind}, got {value!r}."
    return None
