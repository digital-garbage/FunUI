import pytest
import torch


def test_the_official_anchors_are_kept_at_eight_steps_and_other_counts_follow_their_curve():
    from modules.sampling.schedule.nodes import DISTILLED_SIGMAS, distilled
    assert torch.allclose(distilled(8), torch.tensor(DISTILLED_SIGMAS))
    for n in (1, 4, 5, 12, 30):
        s = distilled(n)
        assert len(s) == n + 1 and float(s[0]) == 1.0 and float(s[-1]) == 0.0
        assert bool((s[1:] <= s[:-1]).all())


def test_ltxv_gives_a_falling_schedule_of_the_asked_length():
    from modules.sampling.schedule.nodes import ltxv
    s = ltxv(6, {"samples": torch.zeros(1, 128, 4, 8, 8)})
    assert len(s) == 7 and float(s[-1]) == 0.0 and bool((s[1:] <= s[:-1]).all())


def test_a_comfyui_scheduler_that_gives_another_count_is_read_at_the_asked_count(monkeypatch):
    import comfy.samplers
    from modules.sampling.schedule import nodes
    seven = torch.tensor([1.0, 0.9, 0.7, 0.5, 0.3, 0.2, 0.1, 0.0])           # 8 values for 6 steps: what ddim_uniform does
    monkeypatch.setattr(comfy.samplers, "calculate_sigmas", lambda ms, name, n: seven)
    model = type("M", (), {"get_model_object": lambda self, name: None})()
    out = nodes.sigmas_for("ddim_uniform", 6, model, None)
    assert len(out) == 7 and float(out[0]) == 1.0 and float(out[-1]) == 0.0 and bool((out[1:] <= out[:-1]).all())


def test_a_schedule_with_no_usable_numbers_is_refused_with_words(monkeypatch):
    import comfy.samplers
    from modules.sampling.schedule import nodes
    monkeypatch.setattr(comfy.samplers, "calculate_sigmas", lambda ms, name, n: torch.tensor([float("nan"), 0.0]))
    model = type("M", (), {"get_model_object": lambda self, name: None})()
    with pytest.raises(ValueError, match="cannot make a schedule of 1 step"):
        nodes.sigmas_for("kl_optimal", 1, model, None)
