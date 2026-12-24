import pytest

from backend import modules
from backend.hooks import RunHooks
from backend.modules import ModuleRun
from engine.modules.few_step import server


def test_the_module_declares_one_switch_and_a_setting_set_for_each_kind():
    import engine.modules.few_step as pkg
    decl = modules.validate(modules.read(pkg), source="engine.modules.few_step")
    assert decl.id == "few_step" and decl.station == "sample"
    keys = set(pkg.SETTINGS)
    assert {"enabled", "mode", "pi_adapter", "ptd_adapter", "anyflow_adapter"} <= keys
    assert {s["when"].get("mode") for k, s in pkg.SETTINGS.items() if k.startswith(("pi_", "ptd_", "anyflow_"))} == {"pi_h3", "ptd", "anyflow"}


@pytest.mark.parametrize("mode,given,expected", [
    ("pi_h3", {"pi_adapter": "a", "pi_strength": 0.5, "pi_sound_strength": 0.4, "pi_steps": "2", "ptd_adapter": "other"},
     {"adapter": "a", "strength": 0.5, "sound_strength": 0.4, "steps": "2"}),
    ("ptd", {"pi_adapter": "other", "ptd_adapter": "b"}, {"adapter": "b"}),
    ("anyflow", {"anyflow_adapter": "c", "anyflow_strength": 0.8, "ptd_adapter": "other"}, {"adapter": "c", "strength": 0.8}),
])
def test_each_kind_gets_only_its_own_settings(monkeypatch, mode, given, expected):
    seen = []
    monkeypatch.setitem(server._KINDS, mode, (lambda run: seen.append(dict(run.settings)), server._KINDS[mode][1]))
    server.sample(ModuleRun("few_step", {"enabled": True, "mode": mode, **given}, RunHooks(), None))
    assert seen == [expected]


def test_an_unknown_kind_is_refused():
    with pytest.raises(ValueError, match="pi_h3, ptd or anyflow"):
        server.sample(ModuleRun("few_step", {"mode": "other"}, RunHooks(), None))


def test_streaming_that_continues_motion_refuses_a_dwd_file_before_anything_loads(tmp_path):
    import torch
    from safetensors.torch import save_file
    from backend.jobs import JobFailed
    from backend.modules import Stations, feature_modules
    save_file({"dwd_norm_out.linear.weight": torch.zeros(2, 2)}, str(tmp_path / "dwd"))
    save_file({"proj_in.weight": torch.zeros(2, 2)}, str(tmp_path / "plain"))

    def ask(file, stream):
        plan = [{"module": m, "station": "sample"} for m in ("few_step", "streaming")]
        Stations({"plan": plan, "settings": {"few_step": {"mode": "pi_h3", "pi_adapter": file}, "streaming": stream}}, feature_modules()).check(lambda sha: tmp_path / sha)
    with pytest.raises(JobFailed, match="Continue motion between chunks does not work with a pi-H3 DWD adapter"):
        ask("dwd", {"mode": "plain", "motion_continuity": True})
    ask("plain", {"mode": "plain", "motion_continuity": True})
    ask("dwd", {"mode": "plain", "motion_continuity": False})
    ask("dwd", {"mode": "mix", "motion_continuity": True})
