import subprocess
import sys

import torch

from backend.memory import Memory


def test_an_out_of_memory_ends_the_enhancer_process_first():
    mem = Memory(device="cpu")
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    state = {"loaded": True}

    def kill():
        had = state["loaded"]
        proc.terminate()
        proc.wait(10)
        state["loaded"] = False
        return had
    mem.add_killer(kill)
    assert mem.kill() is True
    assert proc.poll() is not None and state["loaded"] is False
    assert mem.kill() is False                  # nothing left to end: a second out-of-memory does not claim it freed anything


def test_oom_retry_reapplies_the_job_plan_once(monkeypatch):
    from types import SimpleNamespace
    import sys
    from backend.hooks import Addition
    from backend.jobs import Job
    from backend.runner import Runner

    runner = Runner(None, None, "cpu")
    model = torch.nn.Linear(4, 4, bias=False)
    model.weight.data.zero_()
    calls = []

    def attach(run):
        run.hooks.additions.add(model, Addition(torch.ones(1, 4), torch.ones(4, 1), 1.0))

    def run(_manifest, ctx):
        ctx.join("load", model=model)
        calls.append(model(torch.ones(1, 4)).tolist())
        if len(calls) == 1:
            ctx.stations.captures["failed_only"] = {"x": {}}
            raise torch.OutOfMemoryError("injected")
        assert not ctx.stations.captures
        return {"picture": ["ready"]}

    monkeypatch.setitem(sys.modules, "funui_test_retry_model.server", SimpleNamespace(run=run))
    monkeypatch.setitem(sys.modules, "funui_test_retry_module.server", SimpleNamespace(load=attach))
    runner.families = {"fixture": (None, "funui_test_retry_model")}
    runner.modules = {"lora": (SimpleNamespace(station="load", title="LoRA"), "funui_test_retry_module")}
    monkeypatch.setattr(runner.memory, "kill", lambda: True)
    job = Job("test", {"model": {"family": "fixture"}, "plan": [{"station": "load", "module": "lora"}]})
    control = SimpleNamespace(progress=lambda *args: None, begin_again=lambda: [])
    assert runner._call(job, control) == {"picture": ["ready"]}
    assert calls == [[[4.0] * 4], [[4.0] * 4]]
    assert torch.count_nonzero(model(torch.ones(1, 4))) == 0


def test_the_finished_chunks_of_a_failed_run_are_kept_and_those_of_a_stopped_one_are_not():
    from types import SimpleNamespace
    import pytest
    from backend.jobs import Cancelled, Job, JobFailed
    from backend.runner import Runner
    dropped = []
    runner = Runner(None, SimpleNamespace(discard=dropped.append, settle_pieces=lambda shas: None), "cpu")
    for error, kept in ((RuntimeError("cuda broke"), True), (JobFailed("out of memory", stage="sample"), True), (Cancelled(), False)):
        dropped.clear()

        def call(job, control, error=error):
            job.partial = {"parts": ["a", "b"]}
            raise error
        runner._call = call
        with pytest.raises(JobFailed if kept else Cancelled) as got:
            runner(Job("j", {}), None)
        assert dropped == ([] if kept else ["a", "b"])
        if kept:
            assert got.value.results == {"video_parts": ["a", "b"]} and str(error) in got.value.reason
