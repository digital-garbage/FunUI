"""The gallery lists what ComfyUI saved, and deletes only media inside that folder."""

from core import temp_files


def test_saved_files_are_listed_from_output_not_temp(monkeypatch, tmp_path):
    (tmp_path / "FunUI_00001_.mp4").write_bytes(b"x")
    monkeypatch.setattr(temp_files, "output_dir", lambda: str(tmp_path))
    monkeypatch.setattr(temp_files, "temp_dir", lambda: None)
    assert [f["filename"] for f in temp_files.listing(where="output")["files"]] == ["FunUI_00001_.mp4"]
    assert temp_files.listing()["files"] == []


def test_delete_removes_a_media_file_and_nothing_else(monkeypatch, tmp_path):
    out = tmp_path / "out"
    (out / "sub").mkdir(parents=True)
    pic, weights, outside = out / "sub" / "a.png", out / "model.safetensors", tmp_path / "secret.png"
    for f in (pic, weights, outside):
        f.write_bytes(b"x")
    monkeypatch.setattr(temp_files, "output_dir", lambda: str(out))

    assert temp_files.delete("a.png", "sub", "output") == {"deleted": True} and not pic.exists()
    assert not temp_files.delete("model.safetensors", "", "output")["deleted"] and weights.exists()
    assert not temp_files.delete("secret.png", "..", "output")["deleted"] and outside.exists(), "left the folder"
    assert not temp_files.delete("../secret.png", "", "output")["deleted"] and outside.exists()
    assert not temp_files.delete("a.png", "sub", "output")["deleted"], "a second delete should say it is gone"
    assert not temp_files.delete("a.png", "", "input")["deleted"]
    assert not temp_files.delete("a.png", "su\0b", "output")["deleted"], "a NUL byte must be refused, not raise"


def test_the_generated_list_shows_results_and_not_the_apps_own_working_copies(monkeypatch, tmp_path):
    (tmp_path / "funui_upscaled").mkdir()
    for name in ("FunUI_00001_3fa94c1e.mp4", "funui_preview_p_s1_1.mp4", "funui_last_FunUI_00001_3fa94c1e.png", "funui_poster_ab.jpg", "funui_upscaled/FunUI_00001_3fa94c1e_rtx_high.mp4"):
        (tmp_path / name).write_bytes(b"x")
    monkeypatch.setattr(temp_files, "temp_dir", lambda: str(tmp_path))
    assert sorted(f["filename"] for f in temp_files.listing(where="temp")["files"]) == ["FunUI_00001_3fa94c1e.mp4", "FunUI_00001_3fa94c1e_rtx_high.mp4"]


def test_deleting_a_link_in_the_folder_removes_the_link_not_the_file_it_points_at(monkeypatch, tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    real, alias = out / "render.mp4", out / "alias.mp4"
    real.write_bytes(b"x")
    alias.symlink_to(real)
    monkeypatch.setattr(temp_files, "output_dir", lambda: str(out))
    assert temp_files.delete("alias.mp4", "", "output") == {"deleted": True}
    assert real.exists() and not alias.is_symlink()
