from client import stations


def test_the_screen_can_find_continuity_and_it_never_joins_a_job():
    ids = {m["id"] for m in stations.ui_manifest({})["modules"]}
    assert "continuity" in ids
    from client import catalog
    decl = catalog.module_decls()["continuity"]
    assert decl["side"] == "client" and decl["station"] == ""
    assert {"carry", "tail_video", "tail_audio", "tail_seconds", "tail_frames"} <= set(decl["settings"])
    assert all(spec.get("home") == "project" for spec in decl["settings"].values())
