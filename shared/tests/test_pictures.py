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


def test_a_dark_16_bit_picture_stays_dark_and_a_floating_point_one_is_not_black(tmp_path):
    Image.new("I;16", (4, 4), 200).save(tmp_path / "dark.png")
    Image.new("F", (4, 4), 0.5).save(tmp_path / "f.tiff")
    with Image.open(tmp_path / "dark.png") as dark, Image.open(tmp_path / "f.tiff") as grey:
        assert pictures.upright(dark).getpixel((1, 1))[0] <= 1
        assert pictures.upright(grey).getpixel((1, 1))[0] in (127, 128)


@pytest.mark.parametrize("value, seen", [(128 * 257, 128), (65535, 255), (0, 0)])
def test_16_bit_grey_keeps_its_brightness(tmp_path, value, seen):
    im = Image.new("I;16", (4, 4), value)
    im.save(tmp_path / "g.png")
    with Image.open(tmp_path / "g.png") as got:
        assert pictures.upright(got).getpixel((1, 1)) == (seen,) * 3


def test_a_floating_point_picture_with_a_few_over_bright_points_is_not_black():
    im = Image.new("F", (4, 1), 0.5)
    im.putpixel((0, 0), 1.2)
    seen = pictures.upright(im)
    assert seen.getpixel((1, 0)) == (128, 128, 128) and seen.getpixel((0, 0)) == (255, 255, 255)
