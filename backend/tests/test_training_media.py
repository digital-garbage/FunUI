from backend.training import media as media_io


def test_buckets_share_one_shape_or_follow_the_picture():
    assert media_io.bucket_for(1.0, 512, 64) == (512, 512)
    w, h = media_io.bucket_for(16 / 9, 512, 32)
    assert w % 32 == 0 and h % 32 == 0 and w > h
    assert len(set(media_io.buckets_for([1.0, 2.0, 0.5], 512, 64, True))) == 1
    assert len(set(media_io.buckets_for([1.0, 2.0, 0.5], 512, 64, False))) == 3
