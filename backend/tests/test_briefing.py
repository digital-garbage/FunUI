"""A question a module asks while a job runs sits on the job's record, where the page's follower reads it."""
from backend.jobs import Job, RunControl


class Queue:
    def __init__(self):
        self.events = []

    def _emit(self, event):
        self.events.append(event)


def test_the_question_is_on_the_job_until_it_is_answered():
    job, q = Job(id="j", manifest={}), Queue()
    control = RunControl(q, job)
    assert job.to_public()["briefing"] is None
    control.briefing({"id": "3", "question": "Which room?"})
    assert job.to_public()["briefing"] == {"id": "3", "question": "Which room?"}
    control.briefing(None)
    assert job.to_public()["briefing"] is None
    assert [e["type"] for e in q.events] == ["briefing", "briefing"]


def test_progress_and_the_ends_of_a_job_are_in_the_log(caplog):
    import logging
    import time
    job, q = Job(id="abcdef1234567890", manifest={"model": {"family": "h3", "mode": "baseline"}, "size": {"width": 256, "height": 256, "length": 5},
                                                  "sampling": {"steps": 4}, "plan": [{"module": "shot_camera"}], "inputs": {"prompt": "secret words"}}), Queue()
    control = RunControl(q, job)
    with caplog.at_level(logging.INFO):
        for i in range(1, 5):
            control.progress(i, 4)
        control.progress(1, 100)                              # a long run says one line per twentieth, not every step
        control.progress(2, 100)
        control.progress(5, 100)
    lines = [r.getMessage() for r in caplog.records]
    assert [l for l in lines if "sample 4 of 4 (100%)" in l] and sum("of 4" in l for l in lines) == 4
    assert [l for l in lines if "5 of 100" in l] and not [l for l in lines if "2 of 100" in l]
    from backend.jobs import _describe
    said = _describe(job.manifest)
    assert said == "h3 baseline, 256x256, 5 frames, 4 steps, with shot_camera" and "secret" not in said


def test_each_step_says_how_long_it_took(caplog, monkeypatch):
    import logging
    from backend import jobs
    clock = [100.0]
    monkeypatch.setattr(jobs.time, "time", lambda: clock[0])
    control = RunControl(Queue(), Job(id="abcdef1234567890", manifest={}))
    with caplog.at_level(logging.INFO):
        control.mark("sample")
        for done, took in ((1, 9.0), (2, 4.0), (3, 4.0)):
            clock[0] += took
            control.progress(done, 3)
        clock[0] += 1
        control.progress(1, 3)                               # the run starts over: nothing to time from
    lines = [r.getMessage() for r in caplog.records]
    assert "sample 1 of 3 (33%), 9.0s per step, 9s in this stage, about 18s left" in lines[0]
    assert "4.0s per step" in lines[1] and lines[2].endswith("(100%), 4.0s per step, 17s in this stage")
    assert lines[3].endswith("sample 1 of 3 (33%)")
