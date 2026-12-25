"""One value set in the app, followed to the module that uses it: the real stations, compiler, request check and backend step list, for every
setting of every feature and every model. Only the model files are names."""

import json

import pytest

from backend.modules import Stations, feature_modules
from client import catalog, stations
from shared import manifest as manifest_mod
from shared.settings import MODEL_KINDS

INSTALLED = {**{m: (d, f"engine.modules.{m}") for m, d in stations.modules({}).items()}, **feature_modules()}          # also what needs a card this machine lacks
KINDS = sorted(MODEL_KINDS)
FILES = [{"name": f"{kind}_{n}.safetensors", "kind": kind, "sha256": f"{i:x}{n}" * 32} for i, kind in enumerate(KINDS) for n in (1, 2)]
CAPS = {"backend_version": "6.0.0", "families": catalog.family_decls(), "models": FILES, "modules": sorted(catalog.module_decls()),
        "providers": {"attention": ["sdpa", "flash"], "engine": ["native"], "precision": ["bf16", "fp16", "fp32"],
                      "weights": ["stored"] + sorted({w for f in catalog.family_decls().values() for w in f.get("weights") or []})}}


def _other(spec, now, key=""):
    """A value the control can take that is not the one it has."""
    kind = spec["type"]
    if kind == "bool":
        return not now
    if kind == "enum":
        return next(o["value"] for o in spec["options"] if o["value"] != now)
    if kind == "model":
        return next(f["name"] for f in FILES if f["kind"] == spec["kind"])
    if kind in ("int", "float"):
        step = spec.get("step") or 1
        up = now + step
        value = up if up <= spec.get("max", up) else now - step
        return int(value) if kind == "int" else round(float(value), 6)
    return {"color": "#102030"}.get(kind, "7" if "block" in key.lower() else "a marked value")


def _allow(settings, key, values, seen=()):
    """Set what `key` waits for (its `when`), as a person does to be shown the control."""
    for other, want in (settings[key].get("when") or {}).items():
        want = want if isinstance(want, list) else [want]
        if other in settings and other not in seen:
            _allow(settings, other, values, (*seen, key))
            if values.get(other, settings[other]["default"]) not in want:
                values[other] = want[0]


def _cases():
    for family, decl in stations.families(CAPS).items():
        for module_id, module in stations.modules(CAPS).items():
            if module_id not in stations.HIDDEN_MODIFIERS and stations._usable(module, decl):
                yield family, module_id


def _send(family, module, values, beside=None):
    """`beside`: a second feature that must be on for the setting to count."""
    slots, edits, tree = stations.slots_for(family, CAPS), {}, {}
    for one, own in [(module, values)] + ([(beside, {beside.switch: True})] if beside else []):
        if stations.is_station(one):
            edits[f"module.{one.id}"] = own
        else:                                               # the menus keep these in one text, under the name the screen uses
            tree[stations.UI_IDS.get(one.id, one.id)] = own
    if tree:
        edits["settings"] = {"settings": json.dumps(tree)}
    slots, refused = stations.apply_inputs(slots, {"prompt": {"text": "a red fox"}, **edits})
    assert not refused
    return stations.plan(slots, CAPS)


@pytest.mark.parametrize("family,module_id", list(_cases()))
def test_every_setting_of_a_feature_reaches_it(family, module_id):
    module = stations.modules(CAPS)[module_id]
    lost = []
    for key, spec in module.settings.items():
        values = {}
        if module.switch and key != module.switch:
            values[module.switch] = True
        _allow(module.settings, key, values)
        value = values[key] = _other(spec, values.get(key, spec["default"]), key)
        for name, own in module.settings.items():           # a file or a text the feature cannot start without
            if name != key and name not in values and stations._shown(own, module, values):
                if own["type"] == "model" and not own.get("optional"):
                    values[name] = _other(own, "")
                elif own.get("required"):
                    values[name] = "text"
        beside = stations.modules(CAPS).get(spec.get("only_with"))
        if beside is not None and not stations._usable(beside, stations.families(CAPS)[family]):
            continue                                        # nothing for it to count with on this model
        answer = _send(family, module, values, beside)
        sent = answer["prompt"]
        if sent is None:
            lost.append(f"{key}={value!r}: refused: {answer['incomplete']}")
            continue
        assert manifest_mod.check(json.loads(json.dumps(sent))) == []
        want = next(f["sha256"] for f in FILES if f["name"] == value) if spec["type"] == "model" else value
        got = {m: s for _at, m, _fn, s in Stations(sent, INSTALLED).steps}
        if module_id not in got:
            if key != module.switch and not (module.switch is None and spec["type"] == "bool"):
                lost.append(f"{key}={value!r}: the feature is not in the run: {answer['skipped']} {answer['notes']}")
        elif got[module_id].get(key) != want:
            lost.append(f"{key}: sent {want!r}, arrived {got[module_id].get(key)!r}")
    assert lost == []
