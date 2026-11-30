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
