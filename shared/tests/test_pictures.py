"""Pictures are read upright and in 8 bits everywhere."""
import pytest

Image = pytest.importorskip("PIL.Image")
from shared import pictures  # noqa: E402


def test_a_turned_photo_has_the_size_it_is_shown_with(tmp_path):
    im = Image.new("RGB", (40, 30))
    exif = im.getexif()
    exif[pictures.ORIENTATION] = 6
    im.save(tmp_path / "p.jpg", exif=exif)
    with Image.open(tmp_path / "p.jpg") as got:
        assert pictures.shown_size(got) == (30, 40) == pictures.upright(got).size


@pytest.mark.parametrize("value, seen", [(128 * 257, 128), (65535, 255), (0, 0)])
def test_16_bit_grey_keeps_its_brightness(tmp_path, value, seen):
    im = Image.new("I;16", (4, 4), value)
    im.save(tmp_path / "g.png")
    with Image.open(tmp_path / "g.png") as got:
        assert pictures.upright(got).getpixel((1, 1)) == (seen,) * 3
