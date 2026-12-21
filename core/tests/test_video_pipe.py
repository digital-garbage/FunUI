"""Names of files made from other files."""


def test_a_name_made_from_a_name_stays_short_enough_for_a_disk(tmp_path):
    from core import video_pipe
    name = "видео.mp4"
    for _ in range(12):
        name = video_pipe.free_name(str(tmp_path), name, "RealESRGAN_x4plus_anime_6B.pth")
        assert len((video_pipe.parts_name(name) + ".part").encode()) < 255 and name.endswith(".mp4")
