import logging

from backend.stall_watch import StallWatch


def test_a_late_beat_logs_the_stacks_once_and_the_end_of_the_stall(caplog):
    w = StallWatch(late=3.0)
    w.last = 100.0
    with caplog.at_level(logging.WARNING, logger="funui.stall"):
        w.check(102.0)
        assert not caplog.records
        w.check(105.0)
        w.check(106.0)
        assert len([r for r in caplog.records if "stopped answering" in r.getMessage()]) == 1
        w.last = 107.0
        w.check(107.5)
    assert any("answers again" in r.getMessage() for r in caplog.records)
