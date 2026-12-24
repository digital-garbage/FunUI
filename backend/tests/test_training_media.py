import shutil
import subprocess

import pytest
from PIL import Image

from backend.training import media as media_io


def test_buckets_share_one_shape_or_follow_the_picture():
    assert media_io.bucket_for(1.0, 512, 64) == (512, 512)
    w, h = media_io.bucket_for(16 / 9, 512, 32)
    assert w % 32 == 0 and h % 32 == 0 and w > h
    assert media_io.buckets_for([1.0, 2.0, 0.5], 512, 64) == [(512, 512)] * 3


@pytest.fixture
def clip(tmp_path):
    """Four seconds at 24 fps, red on the left and blue on the right; sound only from the second second to the third."""
    if not shutil.which("ffmpeg"):
        pytest.skip("no ffmpeg")
    path = tmp_path / "clip.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "color=red:s=64x64:r=24:d=4", "-f", "lavfi", "-i", "color=blue:s=64x64:r=24:d=4",
                    "-f", "lavfi", "-i", "sine=440:d=4:r=32000", "-filter_complex", "[0][1]hstack[v];[2]volume=enable='not(between(t,1,3))':volume=0[a]",
                    "-map", "[v]", "-map", "[a]", "-pix_fmt", "yuv420p", str(path)], check=True)
    return path


@pytest.mark.parametrize("turn", [90, 180, 270])
def test_a_clip_that_was_filmed_turned_is_read_the_way_a_player_shows_it(clip, tmp_path, turn):
    lying, shown = tmp_path / "phone.mp4", tmp_path / "shown.png"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-display_rotation", str(turn), "-i", str(clip), "-c", "copy", str(lying)], check=True)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(lying), "-frames:v", "1", str(shown)], check=True)       # ffmpeg turns it by itself
    want = media_io.picture(shown)
    assert media_io.size_of(lying, "video") == want.size
    got, _ = media_io.clip_frames(lying, 5, 24, "start", *want.size)
    assert (got[0] - media_io.to_tensor([want])[0]).abs().mean() < 0.02


def test_a_picture_is_upright_whatever_the_file_is_called(tmp_path):
    img = Image.new("RGB", (40, 20), "red")
    exif = img.getexif()
    exif[0x0112] = 6
    img.save(tmp_path / "photo.jpg", exif=exif)
    kept = tmp_path / ("a" * 64)                          # as the backend's store names it
    (tmp_path / "photo.jpg").rename(kept)
    assert media_io.size_of(kept, "image") == (20, 40) == media_io.picture(kept).size


def test_the_sound_is_taken_from_where_the_frames_are(clip):
    from engine.models.h3 import training
    _, begins = media_io.clip_frames(clip, 39, 24, "middle", 64, 32)
    assert 1.1 < begins < 1.3
    loud = lambda at: training.sound_of(clip, "video", 39, media_io, at).abs().mean(dim=(0, 1))
    assert loud(begins)[:3200].mean() > 0.01, "the frames begin where the sound is on"
    assert loud(0.0)[:3200].mean() < 1e-3
    assert media_io.clip_frames(clip, 39, 24, "start", 64, 32)[1] == 0.0


def test_the_sound_follows_the_pictures_at_every_frame_rate(tmp_path):
    from engine.models.h3 import training
    path = tmp_path / "beep.mp4"                              # a white picture and a tone from second 2 to 3, black and silent before and after
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "color=black:size=64x64:rate=48:duration=8,drawbox=color=white:t=fill:enable='between(t,2,3)'",
                    "-f", "lavfi", "-i", "aevalsrc='0.5*sin(2*PI*440*t)*between(t,2,3)':d=8:s=32000", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(path)], check=True)
    for fps in (12, 24, 48):
        pixels, begins = media_io.clip_frames(path, 73, fps, "middle" if fps == 48 else "start", 64, 64)
        if fps == 48:
            pixels, begins = media_io.clip_frames(path, 124, fps, "start", 64, 64)
        frames = len(pixels)
        sound = training.sound_of(path, "video", frames, media_io, begins, fps)
        assert sound.shape == training.sound_of(path, "image", frames, media_io).shape
        seen = [i / frames for i in range(frames) if pixels[i].mean() > 0.5]
        loud = (sound[0, 0].abs() > 0.1).nonzero().flatten() / sound.shape[-1]
        assert abs(seen[0] - float(loud[0])) < 0.04 and abs(seen[-1] - float(loud[-1])) < 0.04, (fps, seen[0], seen[-1], float(loud[0]), float(loud[-1]))
        tone = sound[0, 0, int((seen[0] + 0.03) * sound.shape[-1]):int((seen[-1] - 0.03) * sound.shape[-1])]
        crossings = int(((tone[1:] > 0) != (tone[:-1] > 0)).sum()) / 2 / (len(tone) / 32000)
        assert abs(crossings - 440) < 20, "at its own pitch"


def test_a_sound_that_starts_after_the_picture_keeps_its_place(tmp_path):
    import subprocess
    path = tmp_path / "late.mp4"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc=duration=3:size=64x64:rate=24", "-itsoffset", "1", "-f", "lavfi",
                    "-i", "sine=frequency=440:duration=2", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(path)], check=True)
    wave, rate = media_io.read_audio(path, 3.0)
    level = lambda a, b: float(wave[0, 0, int(a * rate):int(b * rate)].abs().max())  # noqa: E731
    assert level(0, 0.9) < 0.01 < level(1.1, 1.3)


@pytest.mark.parametrize("name,codec", [("a.wav", c) for c in ("pcm_u8", "pcm_s16le", "pcm_s24le", "pcm_s32le", "pcm_f32le")] + [("a.flac", "flac"), ("a.mp3", "libmp3lame")])
def test_sound_is_read_at_its_own_loudness_whatever_its_sample_format(tmp_path, name, codec):
    if not shutil.which("ffmpeg"):
        pytest.skip("no ffmpeg")
    path = tmp_path / name
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "aevalsrc=0.5*sin(2*PI*440*t):d=1:s=32000", "-c:a", codec, *(["-sample_fmt", "s32"] if codec == "flac" else []), str(path)], check=True)
    wave, rate = media_io.read_audio(path, 1.0)
    assert rate == 32000 and 0.45 < float(wave.abs().max()) < 0.55 and abs(float(wave.mean())) < 0.01


@pytest.mark.parametrize("sound", [False, True])
@pytest.mark.parametrize("ending", ["mp4", "webm", "mov", "mkv", "avi"])
def test_the_length_of_a_clip_is_known_in_every_kind_of_file_that_may_be_added(tmp_path, ending, sound):
    if not shutil.which("ffmpeg"):
        pytest.skip("no ffmpeg")
    from client.training import media_io as shown
    from client.training.store import VIDEO_EXT
    assert f".{ending}" in VIDEO_EXT and len(VIDEO_EXT) == 5
    path = tmp_path / f"clip.{ending}"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc=s=64x64:r=24:d=4", *(["-f", "lavfi", "-i", "sine=440:d=6:r=48000"] if sound else []), "-pix_fmt", "yuv420p",
                    *(["-c:v", "libvpx", "-b:v", "200k"] if ending == "webm" else []), str(path)], check=True)
    spare = 1 if ending == "avi" else 0                     # its own index may count an empty picture at the end
    total = media_io.frames_at(path, 0)
    assert 96 <= total <= 96 + spare and media_io.frames_at(path, 12) in (48, 48 + spare)
    assert shown.clip_info(path) == {"frames": total, "fps": 24.0}
    got, begins = media_io.clip_frames(path, 24, 24, "middle", 64, 64)
    assert got.shape[0] == 24 and begins == 1.5


def test_a_clip_of_wide_pixels_is_read_in_its_real_shape_everywhere(tmp_path):
    """Trainer, tagger, reference preparation and the model's own reader: a player shows such a clip twice as wide as it is stored."""
    import shutil
    import subprocess
    if not shutil.which("ffmpeg"):
        pytest.skip("needs ffmpeg")
    from client import videoprep
    from client.training import frames
    from engine.models.h3 import references
    path = tmp_path / "wide.mp4"
    subprocess.run(["ffmpeg", "-y", "-f", "lavfi", "-i", "color=c=red:s=80x80:r=24:d=1,setsar=2", "-pix_fmt", "yuv420p", str(path)], check=True, capture_output=True)
    assert media_io.size_of(path, "video") == (160, 80) == frames.picture(path).size
    info = videoprep._info(path)
    assert (info["w"], info["h"]) == (160, 80) and "scale=160:80" in videoprep._filters(info, {})[0]
    assert tuple(references.load_video(path, 4).shape) == (4, 80, 160, 3)
