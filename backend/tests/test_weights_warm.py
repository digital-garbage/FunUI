import time

from backend import weights


def test_a_big_file_is_read_ahead_and_a_small_one_is_left_alone(tmp_path, monkeypatch):
    big, small = tmp_path / "big.bin", tmp_path / "small.bin"
    big.write_bytes(b"x" * (weights._WARM_CHUNK * 3 + 5))
    small.write_bytes(b"x" * 10)
    monkeypatch.setattr(weights, "_available_memory", lambda: 1 << 40)
    assert weights.warm(big) is True
    assert weights.warm(big) is False                  # once per file
    assert weights.warm(small) is False
    for _ in range(100):                               # the reading threads end by themselves
        if not any(t.name.startswith("funui-warm") for t in __import__("threading").enumerate()):
            break
        time.sleep(0.05)


def test_a_file_that_would_push_other_things_out_of_memory_is_not_read_ahead(tmp_path, monkeypatch):
    f = tmp_path / "f.bin"
    f.write_bytes(b"x" * (weights._WARM_CHUNK * 2))
    monkeypatch.setattr(weights, "_available_memory", lambda: weights._WARM_CHUNK * 3)
    assert weights.warm(f) is False
