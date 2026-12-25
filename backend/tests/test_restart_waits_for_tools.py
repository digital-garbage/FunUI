"""A restart for an add-on install waits for a running upscale or interpolation job, not only for generations."""
from types import SimpleNamespace

from backend.app import Server


def test_a_running_tool_job_counts_as_busy():
    fake = SimpleNamespace(queue=SimpleNamespace(counts=lambda: {"running": 0, "waiting": 0}),
                           tools=SimpleNamespace(busy=lambda: 1), trainer=SimpleNamespace(busy=lambda: False))
    assert Server._busy_now(fake)["running"] == 1


def test_an_idle_server_is_idle():
    fake = SimpleNamespace(queue=SimpleNamespace(counts=lambda: {"running": 0, "waiting": 0}),
                           tools=SimpleNamespace(busy=lambda: 0), trainer=SimpleNamespace(busy=lambda: False))
    assert Server._busy_now(fake) == {"running": 0, "waiting": 0}
