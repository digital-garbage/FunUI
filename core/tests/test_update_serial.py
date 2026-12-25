"""The git jobs share one lock, and a hung fetch is an honest "may be out of date", not a crash."""
import subprocess
import threading
import time

from core import update


def test_a_hung_fetch_answers_fetch_ok_false(monkeypatch):
    real = update._run_git

    def hung(*args, **kw):
        if args and args[0] == "fetch":
            raise subprocess.TimeoutExpired("git fetch", 20)
        return real(*args, **kw)

    monkeypatch.setattr(update, "_run_git", hung)
    answer = update.status(remote=True)
    assert answer["ok"] and answer["fetch_ok"] is False


def test_two_git_jobs_never_run_at_once():
    running, worst = [0], [0]

    def job():
        running[0] += 1
        worst[0] = max(worst[0], running[0])
        time.sleep(0.05)
        running[0] -= 1

    threads = [threading.Thread(target=update.serialised, args=(job,)) for _ in range(4)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert worst[0] == 1


def test_a_package_above_its_cap_is_moved_down_and_the_add_on_is_not_called_present(monkeypatch):
    from core import addons
    monkeypatch.setattr(update, "_installed_version", lambda name: "3.0.14" if name == "preshed" else "9.9.9")
    assert update.above_cap(*update.parse_requirement(addons.PRESHED_PIN))
    camera = next(a for a in addons.ADDONS if a["id"] == "camera") if hasattr(addons, "ADDONS") else None
    if camera is not None:
        assert addons._old(camera)


def test_only_a_less_than_limit_counts_as_above_the_cap(monkeypatch):
    monkeypatch.setattr(update, "_installed_version", lambda name: "3.7.5")
    assert not update.above_cap("spacy", ">=3.8,<3.9")               # below its floor is not above its cap
    monkeypatch.setattr(update, "_installed_version", lambda name: "3.0.14")
    assert update.above_cap("preshed", "<3.0.14")


def test_rollback_refuses_to_drop_a_local_commit(monkeypatch):
    monkeypatch.setattr(update, "rollback_target", lambda: {"commit": "abc", "subject": ""})
    monkeypatch.setattr(update, "_current_branch", lambda: "milestone")
    monkeypatch.setattr(update, "_unique_local_commits", lambda b: ["mine"]); monkeypatch.setattr(update, "_on_origin", lambda b: True)
    import pytest
    with pytest.raises(update.GitUpdateError, match="local commit"):
        update.rollback()


def test_a_second_damaged_shortcut_file_keeps_its_own_copy(tmp_path):
    from core import shortcuts
    p = tmp_path / "shortcuts.json"
    p.write_text("{first")
    shortcuts._set_aside(p, "x")
    shortcuts._set_aside(p, "x")                       # the same damage again: no second copy
    p.write_text("{second")
    shortcuts._set_aside(p, "x")
    assert (tmp_path / "shortcuts.json.bad").read_text() == "{first"
    assert (tmp_path / "shortcuts.json.bad2").read_text() == "{second"
    assert not (tmp_path / "shortcuts.json.bad3").exists()
