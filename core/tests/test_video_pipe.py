"""Names of files made from other files."""


def test_a_name_made_from_a_name_stays_short_enough_for_a_disk(tmp_path):
    from core import video_pipe
    name = "видео.mp4"
    for _ in range(12):
        name = video_pipe.free_name(str(tmp_path), name, "RealESRGAN_x4plus_anime_6B.pth")
        assert len((video_pipe.parts_name(name) + ".part").encode()) < 255 and name.endswith(".mp4")


def test_an_encoder_with_much_to_say_does_not_stall(tmp_path, monkeypatch):
    """A damaged sound track makes ffmpeg print far more than a pipe holds; the clip still ends."""
    import shutil
    import subprocess
    import threading
    import pytest
    from core import video_pipe
    real = shutil.which("ffmpeg")
    if not real:
        pytest.skip("no ffmpeg")
    src, dst = tmp_path / "a.mp4", tmp_path / "b.mp4"
    subprocess.run([real, "-v", "error", "-f", "lavfi", "-i", "testsrc=s=320x240:d=2:r=24", "-pix_fmt", "yuv420p", str(src)], check=True)
    noisy = tmp_path / "ffmpeg"
    noisy.write_text(f'#!/bin/sh\n[ "$1" = "-y" ] && head -c 300000 /dev/zero | tr "\\0" x >&2\nexec "{real}" "$@"\n')
    noisy.chmod(0o755)
    monkeypatch.setattr(video_pipe, "ffmpeg", lambda: str(noisy))
    got = []
    work = threading.Thread(target=lambda: got.append(video_pipe.stream_file(str(src), str(dst), lambda x: x)), daemon=True)
    work.start()
    work.join(60)
    assert got == [48] and dst.stat().st_size > 0
