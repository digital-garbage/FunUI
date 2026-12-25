"""The installer, run for real against a small repository on this disk: no network, nothing outside the test's folder."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "install.sh"
pytestmark = pytest.mark.skipif(os.name == "nt" or not all(shutil.which(t) for t in ("bash", "git", "ffmpeg", "ssh")), reason="needs bash, git, ffmpeg and ssh")


@pytest.fixture
def machine(tmp_path):
    repo = tmp_path / "repo"
    (repo / "requirements").mkdir(parents=True)
    (repo / "requirements" / "ui.txt").write_text("# nothing\n")
    (repo / ".gitignore").write_text(".venv/\n*.sh\n")
    (repo / "client").mkdir()
    (repo / "client" / "__main__.py").write_text("print('the app runs')\n")
    git = lambda *a: subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false", *a], cwd=repo, check=True, capture_output=True)
    git("init", "-q", "-b", "trunk"), git("add", "-A"), git("commit", "-qm", "one")
    home = tmp_path / "home"
    home.mkdir()

    def run(*args, role="ui", **env):
        clean = {k: v for k, v in os.environ.items() if not k.startswith(("FUNUI_", "PYTHONPATH"))}
        return subprocess.run(["bash", str(SCRIPT), role, *args], cwd=tmp_path, capture_output=True, text=True, timeout=300,
                              env={**clean, "HOME": str(home), "FUNUI_REPO": str(repo), "FUNUI_BRANCH": "trunk", "FUNUI_YES": "1", "PIP_NO_INDEX": "1", **env})
    return tmp_path, home, run


def test_an_install_that_was_cut_off_is_finished_by_running_it_again_and_a_folder_may_be_named_from_here(machine):
    where, home, run = machine
    subprocess.run(["git", "clone", "-q", "--branch", "trunk", str(where / "repo"), str(where / "My FunUI")], check=True)
    subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(where / "My FunUI" / ".venv")], check=True)          # cut off before pip came
    got = run(FUNUI_DIR="My FunUI")
    assert got.returncode == 0, got.stdout + got.stderr
    said = subprocess.run([str(home / ".local" / "bin" / "funui")], cwd="/", capture_output=True, text=True, timeout=60)
    assert "the app runs" in said.stdout, said.stderr
    again = run(FUNUI_DIR="My FunUI")
    assert again.returncode == 0 and "Updating FunUI" in again.stdout, again.stdout + again.stderr


def test_a_first_download_that_was_cut_off_is_started_again(machine):
    where, home, run = machine
    here = where / "FunUI"
    subprocess.run(["git", "clone", "-q", "--no-checkout", "--branch", "trunk", str(where / "repo"), str(here)], check=True)
    (here / ".git" / "index.lock").write_text("")                          # as git leaves it when it is ended in the middle
    (where / "FunUI.download").mkdir()                                     # and as this installer does
    got = run(FUNUI_DIR=str(here) + "/")
    assert got.returncode == 0, got.stdout + got.stderr
    assert (here / "client" / "__main__.py").exists() and not (where / "FunUI.download").exists()
    assert len(list(where.glob("FunUI.unfinished-*"))) == 1
    assert run(FUNUI_DIR=str(here)).returncode == 0


def test_running_it_again_leaves_the_code_and_the_models_where_they_were_put(machine):
    import json
    where, home, run = machine
    big, app = where / "big disk", where / "elsewhere"
    note = lambda: json.loads((home / ".funui" / "install.json").read_text())        # noqa: E731
    assert run(FUNUI_DIR=str(app), FUNUI_DATA=str(big)).returncode == 0
    again = run()
    assert again.returncode == 0, again.stdout + again.stderr
    assert (note()["dir"], note()["root"]) == (str(app), str(big)) and not (home / "FunUI").exists()
    big.rename(where / "unplugged")
    gone = run()
    assert gone.returncode != 0 and "not there now" in gone.stderr and note()["root"] == str(big)
    assert run(FUNUI_DATA=str(app)).returncode == 0 and note()["root"] == str(app), "a folder named now is taken"


def test_an_update_that_cannot_be_written_leaves_the_installed_copy_whole(machine, tmp_path):
    where, home, run = machine
    here, repo = where / "FunUI", where / "repo"
    assert run(FUNUI_DIR=str(here)).returncode == 0
    git = lambda *a: subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false", *a], cwd=repo, check=True, capture_output=True)        # noqa: E731
    (repo / "client" / "__main__.py").write_text("print('newer')\n")
    (repo / "new.txt").write_text("new\n")
    git("add", "-A"), git("commit", "-qm", "two")
    fake = where / "bin"
    fake.mkdir()
    real = shutil.which("git")
    (fake / "git").write_text(f"""#!/usr/bin/env bash
for a in "$@"; do if [ "$a" = merge ]; then echo half > "{here}/new.txt"; echo half > "{here}/client/__main__.py"; echo "No space left on device" >&2; exit 128; fi; done
exec "{real}" "$@"
""")
    (fake / "git").chmod(0o755)
    got = run(FUNUI_DIR=str(here), PATH=f"{fake}:{os.environ['PATH']}")
    assert got.returncode != 0 and "could not be written" in got.stderr
    assert not (here / "new.txt").exists() and "the app runs" in (here / "client" / "__main__.py").read_text()
    assert run(FUNUI_DIR=str(here)).returncode == 0 and "newer" in (here / "client" / "__main__.py").read_text()


@pytest.mark.parametrize("shell,there,written", [("bash", None, ".bash_profile"), ("bash", ".profile", ".profile"), ("fish", None, ".config/fish/conf.d/funui.fish")])
def test_a_new_terminal_finds_the_command_whatever_shell_it_opens(machine, shell, there, written):
    where, home, run = machine
    if there:
        (home / there).write_text("# mine\n")
    for _ in range(2):
        got = run(FUNUI_DIR=str(where / "FunUI"), SHELL=f"/bin/{shell}")
        assert got.returncode == 0, got.stderr
    text = (home / written).read_text()
    assert text.count("FunUI: launchers") == 1 and (not there or text.startswith("# mine"))
    if shell == "bash":
        found = subprocess.run(["bash", "-l", "-c", "command -v funui"], capture_output=True, text=True, env={"HOME": str(home), "PATH": "/usr/bin:/bin"})
        assert found.stdout.strip() == str(home / ".local" / "bin" / "funui")


def test_a_login_file_that_reads_the_other_one_is_left_alone(machine):
    where, home, run = machine
    (home / ".bash_profile").write_text(". ~/.bashrc\n")
    assert run(FUNUI_DIR=str(where / "FunUI"), SHELL="/bin/bash").returncode == 0
    assert (home / ".bash_profile").read_text() == ". ~/.bashrc\n" and "launchers" in (home / ".bashrc").read_text()


@pytest.mark.parametrize("why", ["no package", "no manager"])
def test_an_install_goes_on_without_ffmpeg_when_the_system_has_no_package_for_it(machine, why):
    where, home, run = machine
    tools = where / "tools"                                   # the commands of a system without ffmpeg
    tools.mkdir()
    for folder in ("/usr/local/bin", "/usr/bin", "/bin"):
        for f in Path(folder).glob("*"):
            if f.name not in ("ffmpeg", "apt-get", "brew", "dnf", "pacman", "zypper") and not (tools / f.name).exists():
                (tools / f.name).symlink_to(f)
    py = tools / "python3"
    if not py.exists():
        py.symlink_to(sys.executable)
    asked = where / "asked"
    if why == "no package":
        (tools / "dnf").write_text(f'#!/bin/sh\necho "$@" >> {asked}\necho "No match for argument: ffmpeg" >&2\nexit 1\n')
        (tools / "dnf").chmod(0o755)
        (tools / "sudo").unlink(missing_ok=True)
        (tools / "sudo").write_text('#!/bin/sh\nexec "$@"\n'), (tools / "sudo").chmod(0o755)
    got = run(FUNUI_DIR=str(where / "FunUI"), PATH=str(tools))
    assert got.returncode == 0, got.stdout + got.stderr
    assert "ffmpeg is missing. Pictures work" in got.stdout and (where / "FunUI" / "client").is_dir()
    assert asked.exists() == (why == "no package")


def test_startup_options_are_taken_and_named_and_the_ones_that_make_no_sense_are_refused(machine):
    _, _, run = machine
    done = run("--xverbose")
    assert done.returncode == 0, done.stderr
    assert "funui --xverbose" in done.stdout
    for args in (("--direct",), ("--run-after-installation",), ("--nonsense",)):
        refused = run(*args)
        assert refused.returncode == 2 and args[0] in refused.stderr
