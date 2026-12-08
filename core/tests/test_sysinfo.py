

def test_live_numbers_have_the_shape_the_menubar_reads_and_never_raise():
    from core import sysinfo
    got = sysinfo.live()
    assert set(got) >= {"ram", "gpu"} and isinstance(got["ram"], dict) and isinstance(got["gpu"], dict)
    if got["ram"]:
        assert got["ram"]["total_gb"] > 0 and got["ram"]["used_gb"] >= 0
