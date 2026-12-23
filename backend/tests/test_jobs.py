import threading
import time

import pytest

from backend.jobs import JobFailed, Queue, RunControl  # noqa: E402
from shared.manifest import ManifestError  # noqa: E402

SHA = "a" * 64


def manifest(seed=1, version="t"):
    return {"manifest_version": 1, "backend_version": version,
            "model": {"family": "sd15", "mode": "baseline", "files": {"denoiser": {"name": "x", "sha256": SHA}}},
            "inputs": {"prompt": "p", "negative": "", "media": {}}, "size": {"width": 64, "height": 64, "length": 1, "fps": 1},
            "seed": seed, "sampling": {}, "settings": {}, "plan": [], "hooks": {}, "providers": {}, "timeline": [],
            "outputs": ["picture"]}


def wait(cond, timeout=5.0):
    end = time.time() + timeout
    while time.time() < end:
        if cond():
            return True
        time.sleep(0.01)
    return False


def test_same_manifest_same_job_and_results_kept(tmp_path):
    q = Queue(tmp_path, lambda job, c: {"picture": ["r"]}, "t")
    q.start()
    try:
        a = q.submit(manifest())
        assert q.submit(manifest()).id == a.id
        assert wait(lambda: q.get(a.id).state == "done")
        assert q.submit(manifest()).results == {"picture": ["r"]}
    finally:
        q.stop()


def test_refuses_other_backend_and_bad_shape(tmp_path):
    q = Queue(tmp_path, lambda j, c: {}, "t")
    with pytest.raises(ManifestError, match="Plan it again"):
        q.submit(manifest(version="other"))
    bad = manifest()
    bad["seed"] = -1
    with pytest.raises(ManifestError):
        q.submit(bad)


def test_cancel_waiting_and_running(tmp_path):
    started = threading.Event()

    def runner(job, control):
        started.set()
        while True:
            control.check_cancel()
            time.sleep(0.01)

    q = Queue(tmp_path, runner, "t")
    a, b = q.submit(manifest(1)), q.submit(manifest(2))
    q.start()
    try:
        assert started.wait(5)
        q.cancel(b.id)
        assert q.get(b.id).state == "cancelled"
        q.cancel(a.id)
        assert wait(lambda: q.get(a.id).state == "cancelled")
        assert not q.busy()
    finally:
        q.stop()


def test_reorder_must_name_every_waiting_job(tmp_path):
    q = Queue(tmp_path, lambda j, c: {}, "t")
    ids = [q.submit(manifest(i)).id for i in range(3)]
    with pytest.raises(ValueError):
        q.reorder(ids[:2])
    with pytest.raises(ValueError):
        q.reorder(ids[:2] + ids[:1])
    assert q.reorder(ids[::-1]) == ids[::-1]
    q2 = Queue(tmp_path, lambda j, c: {}, "t")         # the order survives a restart
    assert q2.order == ids[::-1]


def test_failures_are_reasons_and_server_lives(tmp_path):
    def runner(job, control):
        if job.manifest["seed"] == 1:
            raise JobFailed("no room", stage="sample")
        raise RuntimeError("bug")

    q = Queue(tmp_path, runner, "t")
    a, b = q.submit(manifest(1)), q.submit(manifest(2))
    q.start()
    try:
        assert wait(lambda: q.get(b.id).state == "failed")
        assert q.get(a.id).error["reason"] == "no room" and q.get(a.id).error["stage"] == "sample"
        assert "bug" in q.get(b.id).error["reason"]
    finally:
        q.stop()


def test_running_job_at_restart_is_failed_not_rerun(tmp_path):
    q = Queue(tmp_path, lambda j, c: {}, "t")
    job = q.submit(manifest())
    job.state = "running"
    q._save(job)
    q2 = Queue(tmp_path, lambda j, c: {}, "t")
    assert q2.get(job.id).state == "failed" and "stopped" in q2.get(job.id).error["reason"]
    assert q2.order == []


def test_unready_job_waits_without_blocking_others(tmp_path):
    ready = {"x": False}
    ran = []
    q = Queue(tmp_path, lambda j, c: ran.append(j.manifest["seed"]) or {}, "t",
              ready=lambda j: j.manifest["seed"] != 1 or ready["x"])
    a, b = q.submit(manifest(1)), q.submit(manifest(2))
    q.start()
    try:
        assert wait(lambda: q.get(b.id).state == "done")
        assert q.get(a.id).state == "queued" and q.busy()
        ready["x"] = True
        q.poke()
        assert wait(lambda: q.get(a.id).state == "done")
        assert ran == [2, 1]
    finally:
        q.stop()


def test_unreadable_job_file_is_set_aside(tmp_path):
    (tmp_path / "jobs").mkdir()
    (tmp_path / "jobs" / "x.json").write_text("{nope")
    Queue(tmp_path, lambda j, c: {}, "t")
    assert list((tmp_path / "jobs").glob("x.json.unreadable-*"))


def test_worker_survives_a_job_that_cannot_be_checked(tmp_path):
    def ready(job):
        if job.manifest["seed"] == 1:
            raise RuntimeError("broken")
        return True

    q = Queue(tmp_path, lambda j, c: {}, "t", ready=ready)
    a, b = q.submit(manifest(1)), q.submit(manifest(2))
    q.start()
    try:
        assert wait(lambda: q.get(b.id).state == "done")
        assert q.get(a.id).state == "failed" and "could not be checked" in q.get(a.id).error["reason"]
        assert q._thread.is_alive() and not q.busy()
    finally:
        q.stop()


def test_worker_survives_a_full_disk(tmp_path, monkeypatch):
    q = Queue(tmp_path, lambda j, c: {}, "t")
    q.start()
    try:
        def full(*a, **k):
            raise OSError(28, "No space left on device")
        monkeypatch.setattr(q, "_write", full)
        a = q.submit(manifest(1))
        assert wait(lambda: q.get(a.id).state == "done")
        b = q.submit(manifest(2))
        assert wait(lambda: q.get(b.id).state == "done")
        assert "No space" in q.save_error
    finally:
        q.stop()


def test_waiting_job_from_an_older_backend_is_not_run_after_an_update(tmp_path):
    q = Queue(tmp_path, lambda j, c: {}, "old")
    job = q.submit(manifest(version="old"))
    q2 = Queue(tmp_path, lambda j, c: {}, "new")
    assert q2.get(job.id).state == "failed" and "Plan it again" in q2.get(job.id).error["reason"]
    assert q2.order == []


def test_odd_types_in_a_manifest_are_refused_not_crashed(tmp_path):
    q = Queue(tmp_path, lambda j, c: {}, "t")
    for bad in ({"media": ["x"]}, {"media": "x"}):
        m = manifest()
        m["inputs"].update(bad)
        with pytest.raises(ManifestError, match="media"):
            q.submit(m)
    m = manifest(seed=2 ** 64)
    with pytest.raises(ManifestError, match="seed"):
        q.submit(m)
    with pytest.raises(ValueError):
        q.reorder([1, "a"])


def test_a_run_that_ignores_stop_ends_the_server_process(tmp_path):
    started, ended = threading.Event(), threading.Event()
    release = threading.Event()

    def runner(job, control):
        started.set()
        release.wait(20)                       # a hung run: never looks at the cancel flag
        return {}

    q = Queue(tmp_path, runner, "t")
    q.WATCH_EVERY, q.CANCEL_GRACE = 0.05, 0.2
    q.on_stuck = ended.set
    a = q.submit(manifest(1))
    q.start()
    try:
        assert started.wait(5)
        q.cancel(a.id)
        assert ended.wait(5), "a Stop ignored for the grace time must end the process"
        assert Queue(tmp_path, runner, "t").get(a.id).state == "cancelled"          # what the restarted server says of it
    finally:
        release.set()
        q.stop()


def test_a_growing_result_is_announced_and_gone_when_the_run_ends(tmp_path):
    seen = []

    def run(job, control):
        assert control.partial("video", "b" * 64, 20, 100) is None
        seen.append(dict(job.partial))
        assert control.partial("video", "c" * 64, 40, 100) == "b" * 64          # the shorter one is handed back to be dropped
        seen.append(dict(job.partial))
        return {"video": ["d" * 64]}

    q = Queue(tmp_path, run, "t")
    q.start()
    try:
        a = q.submit(manifest())
        assert wait(lambda: q.get(a.id).state == "done")
        job = q.get(a.id)
        assert job.partial is None and job.results == {"video": ["d" * 64]}
        assert [(p["frames"], p["n"]) for p in seen] == [(20, 1), (40, 2)]
        assert "partial" in job.to_public()
    finally:
        q.stop()


def test_parts_of_a_growing_result_are_listed_in_order_and_replace_nothing(tmp_path):
    seen = []

    def run(job, control):
        assert control.partial("video", "a" * 64, 17, 100, part=True) is None
        assert control.partial("video", "b" * 64, 34, 100, part=True) is None
        seen.append(dict(job.partial))
        return {"video": ["d" * 64]}

    q = Queue(tmp_path, run, "t")
    q.start()
    try:
        a = q.submit(manifest())
        assert wait(lambda: q.get(a.id).state == "done")
        assert seen[0]["parts"] == ["a" * 64, "b" * 64] and seen[0]["frames"] == 34 and seen[0]["n"] == 2 and "sha" not in seen[0]
    finally:
        q.stop()


def test_a_waiting_job_whose_plan_was_edited_is_not_run(tmp_path):
    import json
    q = Queue(tmp_path, lambda j, c: {}, "t")
    job = q.submit(manifest(1))
    path = next((tmp_path / "jobs").glob("*.json"))
    data = json.loads(path.read_text(encoding="utf-8"))
    data["manifest"]["seed"] = 99
    path.write_text(json.dumps(data), encoding="utf-8")
    q2 = Queue(tmp_path, lambda j, c: {}, "t")
    assert q2.get(job.id).state == "failed" and "changed" in q2.get(job.id).error["reason"]



def test_a_stop_that_was_answered_does_not_restart_the_server_during_the_next_job(tmp_path):
    first_started, second_running, stuck = threading.Event(), threading.Event(), threading.Event()

    def runner(job, control):
        if job.manifest["seed"] == 1:
            first_started.set()
            while not control.cancel.is_set():
                time.sleep(0.01)
            control.check_cancel()
        second_running.set()
        time.sleep(0.6)                        # longer than the grace: the old Stop must not count against this run
        return {}

    q = Queue(tmp_path, runner, "t")
    q.WATCH_EVERY, q.CANCEL_GRACE = 0.3, 0.2
    q.on_stuck = stuck.set
    a = q.submit(manifest(1))
    b = q.submit(manifest(2))
    q.start()
    try:
        assert first_started.wait(5)
        q.cancel(a.id)
        assert second_running.wait(5)
        assert wait(lambda: q.get(b.id).state == "done", 5)
        assert not stuck.is_set()
    finally:
        q.stop()


def test_a_finished_result_waits_for_room_on_a_full_disk_and_stop_ends_the_wait(tmp_path, monkeypatch):
    import errno
    from types import SimpleNamespace
    from backend.assets import Assets
    from backend.runner import JobContext
    monkeypatch.setattr(JobContext, "ROOM_WAIT", 0.02)
    store, real, room = Assets(tmp_path / "s"), Assets.put, threading.Event()

    def put(self, data, kind=""):
        if not room.is_set():
            raise OSError(errno.ENOSPC, "No space left on device")
        return real(self, data, kind)
    monkeypatch.setattr(Assets, "put", put)

    def run(job, control):
        ctx = JobContext(job.id, None, None, None, control, None, store)
        with pytest.raises(OSError, match="other"):                         # any other trouble is said at once
            ctx.when_room(lambda: (_ for _ in ()).throw(OSError(errno.EACCES, "other")))
        tries = []
        ctx.when_room(lambda: tries.append(1) or (len(tries) < 2 and (_ for _ in ()).throw(ValueError("ffmpeg: No space left on device"))))
        return {"video": [ctx.save(b"minutes of work", "video/mp4")]}
    q = Queue(tmp_path / "q", run, "t")
    q.start()
    first, second = q.submit(manifest(1)), q.submit(manifest(2))
    assert wait(lambda: q.jobs[first.id].progress and q.jobs[first.id].progress["stage"] == "disk_full")
    q.cancel(first.id)
    assert wait(lambda: q.jobs[first.id].state == "cancelled")
    assert wait(lambda: q.jobs[second.id].progress and q.jobs[second.id].progress["stage"] == "disk_full")
    room.set()
    assert wait(lambda: q.jobs[second.id].state == "done")
    assert store.path(q.jobs[second.id].results["video"][0]).read_bytes() == b"minutes of work"


def test_a_finished_job_is_made_again_after_the_code_changed(tmp_path, monkeypatch):
    made = []

    def server(code):
        q = Queue(tmp_path, lambda job, c: made.append(code) or {"picture": [code]}, "t", code=code)
        q.start()
        return q
    for code, want in (("one", ["one"]), ("one", ["one"]), ("two", ["two"])):
        q = server(code)
        a = q.submit(manifest())
        assert wait(lambda: q.get(a.id).state == "done") and q.get(a.id).results == {"picture": want}
        q.stop()
    assert made == ["one", "two"]


def test_a_crashed_run_says_why_the_server_left(tmp_path, monkeypatch):
    q = Queue(tmp_path, lambda job, c: {}, "t")
    job = q.submit(manifest())
    job.state = "running"
    q._save(job)
    monkeypatch.setenv("FUNUI_LAST_EXIT", "it crashed inside native code")
    assert Queue(tmp_path, lambda job, c: {}, "t").get(job.id).error["reason"].endswith("was running: it crashed inside native code.")


def test_what_was_finished_before_a_failure_stays_and_a_refusal_is_marked(tmp_path):
    def runner(job, control):
        exc = JobFailed("pick another file", stage="load", module="m", refused=job.manifest["seed"] == 1)
        exc.results = {"video_parts": ["p"]} if job.manifest["seed"] == 2 else {}
        raise exc
    q = Queue(tmp_path, runner, "t")
    q.start()
    try:
        a, b = q.submit(manifest(1)), q.submit(manifest(2))
        assert wait(lambda: q.get(b.id).state == "failed")
        assert q.get(a.id).error["refused"] is True and q.get(a.id).results == {}
        assert "refused" not in q.get(b.id).error and q.get(b.id).results == {"video_parts": ["p"]}
    finally:
        q.stop()


def test_a_second_attempt_starts_its_growing_result_afresh_and_its_versions_go_on_rising(tmp_path):
    q = Queue(tmp_path, lambda j, c: {}, "t")
    job = q.submit(manifest())
    control = RunControl(q, job)
    control.partial("video", "a", 10, 30, part=True)
    control.partial("video", "b", 20, 30, part=True)
    assert control.begin_again() == ["a", "b"] and job.partial is None
    control.partial("video", "c", 10, 30, part=True)
    assert job.partial["parts"] == ["c"] and job.partial["n"] == 3


def test_only_the_newest_jobs_hold_what_their_modules_captured(tmp_path, monkeypatch):
    from backend import jobs as jobs_mod
    monkeypatch.setattr(jobs_mod, "KEEP_CAPTURES", 2)

    def runner(job, control):
        job.captures = {"m": {"x": {"data": "big"}}}
        return {"video": ["v"]}
    q = Queue(tmp_path, runner, "t")
    q.start()
    try:
        ids = [q.submit(manifest(i)).id for i in range(4)]
        assert wait(lambda: q.get(ids[-1]).state == "done" and not q.busy())
        assert [bool(q.get(i).captures) for i in ids] == [False, False, True, True]
        assert "big" not in (q.dir / f"{ids[0]}.json").read_text()
    finally:
        q.stop()


def test_a_finished_job_whose_files_were_cleaned_runs_again(tmp_path):
    kept, runs = {"r"}, []
    q = Queue(tmp_path, lambda job, c: runs.append(1) or {"picture": ["r"]}, "t", holds=lambda sha: sha in kept)
    q.start()
    try:
        a = q.submit(manifest())
        assert wait(lambda: q.get(a.id).state == "done")
        q.submit(manifest())
        assert len(runs) == 1
        kept.clear()
        assert q.submit(manifest()).state == "queued"
        assert wait(lambda: len(runs) == 2 and q.get(a.id).state == "done")
    finally:
        q.stop()


def test_a_run_that_was_stopped_early_is_made_again_and_one_being_stopped_is_waited_for(tmp_path):
    runs, slow = [], threading.Event()

    def runner(job, control):
        control.soft_ok = job.manifest["seed"] == 1
        runs.append(job)
        for part in range(1, 6):
            if len(runs) in (1, 3):                         # the first run of each request gives its Stop time to arrive
                slow.set()
                time.sleep(0.1)
            if control.soft.is_set():
                return {"video": [f"{part} of 5"]}
            control.check_cancel()
        return {"video": ["whole"]}

    q = Queue(tmp_path, runner, "t")
    q.start()
    try:
        for seed, left in ((1, "done"), (2, "cancelled")):
            slow.clear()
            first = q.submit(manifest(seed))
            assert slow.wait(5)
            q.cancel(first.id, soft=True)
            again = q.submit(manifest(seed))                 # Generate, right after Stop
            assert again is not first and first.state == left
            assert wait(lambda: again.state == "done") and again.results == {"video": ["whole"]}
            assert q.submit(manifest(seed)) is again, "a whole result is still its own answer"
        assert len(runs) == 4
    finally:
        q.stop()


def test_a_result_that_was_cut_short_is_still_known_as_such_after_a_restart(tmp_path):
    q = Queue(tmp_path, lambda j, c: (setattr(c, "soft_ok", True), c.soft.set(), {"video": ["part"]})[-1], "t")
    q.start()
    try:
        job = q.submit(manifest())
        assert wait(lambda: job.state == "done") and job.cut
    finally:
        q.stop()
    later = Queue(tmp_path, lambda j, c: {}, "t")
    assert later.get(job.id).cut and later.submit(manifest()).state == "queued"
