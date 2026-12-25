"""rollback() and checkout() against a real git repo -- specifically the
auto-stash behaviour: a dirty tree used to refuse both outright ("commit or
stash them by hand"); it now stashes for you and says so, because whatever
was left uncommitted right before "undo the last update" or "switch branch"
is essentially never the point of doing either.

Real git, not mocks: `_run_git` shells out, and the only thing worth trusting
here is what git itself reports after the fact.
"""

import subprocess

import pytest

from core import update


def _git(repo, *args):
    return subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True)


@pytest.fixture
def repo(tmp_path, monkeypatch):
    r = tmp_path / "repo"
    r.mkdir()
    _git(r, "init", "-q", "-b", "main")
    _git(r, "config", "user.email", "test@example.com")
    _git(r, "config", "user.name", "Test")
    # This machine's global git config signs commits by default, which needs
    # a gpg binary the test environment does not have -- irrelevant to what
    # is under test here, and a real commit would fail with a gpg error
    # before ever reaching the code being exercised.
    _git(r, "config", "commit.gpgsign", "false")
    (r / "a.txt").write_text("one\n")
    _git(r, "add", "a.txt")
    _git(r, "commit", "-q", "-m", "first")
    monkeypatch.setattr(update, "REPO_ROOT", r)
    return r


# --- _stash_if_dirty, directly ---------------------------------------------

def test_a_clean_tree_is_not_stashed(repo):
    assert update._stash_if_dirty("testing", "HEAD") is None
    assert _git(repo, "stash", "list").stdout.strip() == ""


def test_a_dirty_tree_is_stashed_and_the_message_says_so(repo):
    (repo / "a.txt").write_text("changed\n")
    message = update._stash_if_dirty("testing", "HEAD")
    assert message and "testing" in message
    assert not update._is_dirty()
    assert message in _git(repo, "stash", "list").stdout


def test_a_new_file_of_ones_own_stays_unless_the_target_holds_its_name(repo):
    (repo / "new.txt").write_text("scratch\n")
    assert update._stash_if_dirty("testing", "HEAD") is None
    assert (repo / "new.txt").read_text() == "scratch\n"
    _git(repo, "checkout", "-q", "-b", "holds-it")
    _git(repo, "add", "new.txt")
    _git(repo, "commit", "-q", "-m", "theirs")
    _git(repo, "checkout", "-q", "-")
    (repo / "new.txt").write_text("mine\n")
    assert "new files" in update._stash_if_dirty("testing", "holds-it")
    assert not (repo / "new.txt").exists()


def test_the_stash_is_real_and_recoverable(repo):
    (repo / "a.txt").write_text("changed\n")
    update._stash_if_dirty("testing", "HEAD")
    popped = _git(repo, "stash", "pop")
    assert popped.returncode == 0, popped.stderr
    assert (repo / "a.txt").read_text() == "changed\n"


# --- rollback() -------------------------------------------------------------

def test_rollback_auto_stashes_instead_of_refusing(repo):
    (repo / "a.txt").write_text("two\n")
    _git(repo, "commit", "-am", "second")  # HEAD@{1} now exists to roll back to
    (repo / "a.txt").write_text("uncommitted edit\n")

    _git(repo, "update-ref", "refs/remotes/origin/pub", "HEAD")        # what was rolled back is on origin too
    result = update.rollback()
    assert "stashed" in result, "a dirty tree still refused instead of stashing"
    assert not update._is_dirty()
    assert (repo / "a.txt").read_text() == "one\n"  # actually rolled back


def test_rollback_on_a_clean_tree_says_nothing_was_stashed(repo):
    (repo / "a.txt").write_text("two\n")
    _git(repo, "commit", "-am", "second")

    _git(repo, "update-ref", "refs/remotes/origin/pub", "HEAD")        # what was rolled back is on origin too
    result = update.rollback()
    assert "stashed" not in result


def test_rollback_after_a_branch_switch_keeps_the_branch_on_its_own_history(repo):
    """Roll back undoes this branch's last move. A Switch branch is not one: resetting to where HEAD stood
    before the switch would drag this branch onto the other branch's commit."""
    first = _git(repo, "rev-parse", "HEAD").stdout.strip()
    (repo / "a.txt").write_text("two\n")
    _git(repo, "commit", "-am", "second")
    second = _git(repo, "rev-parse", "HEAD").stdout.strip()
    _git(repo, "checkout", "-q", "-b", "other", first)
    (repo / "b.txt").write_text("other\n")
    _git(repo, "add", "b.txt")
    _git(repo, "commit", "-m", "elsewhere")
    elsewhere = _git(repo, "rev-parse", "HEAD").stdout.strip()
    main = _git(repo, "branch", "--format=%(refname:short)").stdout.split()
    main = next(b for b in main if b != "other")
    _git(repo, "checkout", "-q", main)
    target = update.rollback_target()
    assert target["commit"] == first and target["branch"] == _git(repo, "rev-parse", "--abbrev-ref", "HEAD").stdout.strip()
    assert target["version"] == "", "no VERSION file in that commit: nothing is made up"
    _git(repo, "update-ref", "refs/remotes/origin/pub", "HEAD")        # what was rolled back is on origin too
    update.rollback()
    head = _git(repo, "rev-parse", "HEAD").stdout.strip()
    assert head == first and head != elsewhere and second != head


def test_the_rollback_target_names_the_version_it_goes_back_to(repo):
    for number in ("6.0.0", "6.1.0"):
        (repo / "VERSION").write_text(number + "\n")
        _git(repo, "add", "VERSION")
        _git(repo, "commit", "-m", number)
    assert update.rollback_target()["version"] == "6.0.0"


def test_rollback_still_refuses_when_there_is_nothing_to_roll_back_to(repo):
    """Auto-stash is not a reason to skip the OTHER refusal: a fresh repo with
    no prior HEAD position has nothing for a rollback to mean. The target is
    read before anything is stashed, so this refuses before touching the tree
    at all -- stashing first would manufacture a rollback target out of the
    stash's own reflog entry (the real bug this ordering fixes)."""
    (repo / "a.txt").write_text("uncommitted\n")
    with pytest.raises(update.GitUpdateError, match="Nothing to roll back to"):
        _git(repo, "update-ref", "refs/remotes/origin/pub", "HEAD")        # what was rolled back is on origin too
        update.rollback()
    assert update._is_dirty(), "the tree was stashed despite the rollback being refused"


# --- checkout() --------------------------------------------------------------

def test_checkout_auto_stashes_instead_of_refusing(repo):
    _git(repo, "checkout", "-q", "-b", "other")
    _git(repo, "checkout", "-q", "main")
    (repo / "a.txt").write_text("uncommitted on main\n")

    result = update.checkout("other", pull_after=False)
    assert "stashed" in result
    assert update._current_branch() == "other"
    assert not update._is_dirty()


def test_checkout_on_a_clean_tree_says_nothing_was_stashed(repo):
    _git(repo, "checkout", "-q", "-b", "other")
    _git(repo, "checkout", "-q", "main")

    result = update.checkout("other", pull_after=False)
    assert "stashed" not in result


def test_checkout_still_refuses_a_branch_that_does_not_exist(repo):
    (repo / "a.txt").write_text("uncommitted\n")
    with pytest.raises(update.GitUpdateError, match="not available"):
        update.checkout("nope", pull_after=False)
    # Refused before anything was touched -- including the stash, which would
    # otherwise fire on every malformed request.
    assert update._is_dirty()


def test_a_stash_is_disclosed_even_when_the_checkout_step_itself_then_fails(repo, tmp_path):
    """the stash already happened by the time
    `git checkout` can fail for a reason that has nothing to do with the
    stash (here, the target branch is checked out in another worktree) --
    the raised error used to say nothing about it, leaving local changes
    stashed with no on-screen sign it ever happened."""
    _git(repo, "branch", "other")
    other_wt = tmp_path / "other-worktree"
    added = _git(repo, "worktree", "add", str(other_wt), "other")
    assert added.returncode == 0, added.stderr

    (repo / "a.txt").write_text("uncommitted\n")
    with pytest.raises(update.GitUpdateError, match="stashed first"):
        update.checkout("other", pull_after=False)

    # The stash is real, not just claimed in the message.
    assert "FunUI: auto-stashed" in _git(repo, "stash", "list").stdout


def test_a_stash_is_disclosed_when_pull_fails_after_a_successful_switch(repo):
    """checkout(pull_after=True) -- the actual default the real "Switch to"
    control uses -- checks out the branch (succeeds) and then calls pull()
    (which can still fail on its own, here because no "origin" remote is
    configured). That failure, inside pull(), must still name the stash."""
    _git(repo, "checkout", "-q", "-b", "other")
    _git(repo, "checkout", "-q", "main")
    _git(repo, "update-ref", "refs/remotes/origin/other", "other")      # origin has the branch, but no remote is configured to pull from
    (repo / "a.txt").write_text("uncommitted\n")

    with pytest.raises(update.GitUpdateError, match="stashed first"):
        update.checkout("other", pull_after=True)

    # The checkout itself succeeded before pull() failed.
    assert update._current_branch() == "other"
    assert "FunUI: auto-stashed" in _git(repo, "stash", "list").stdout


def test_a_stash_is_disclosed_when_the_reset_itself_then_fails(repo, monkeypatch):
    """rollback()'s own `git reset --hard` can fail too, after a successful
    stash -- simulated here (a healthy `git reset --hard` to a real commit
    is not something that fails on demand), but the code path and the
    stash-loss it would otherwise cause are real."""
    _git(repo, "commit", "--allow-empty", "-q", "-m", "second")  # a real HEAD@{1}
    (repo / "a.txt").write_text("uncommitted\n")

    real_run_git = update._run_git

    def fake_run_git(*args, **kwargs):
        if args and args[0] == "reset":
            return subprocess.CompletedProcess(args, 1, stdout="", stderr="simulated reset failure")
        return real_run_git(*args, **kwargs)

    monkeypatch.setattr(update, "_run_git", fake_run_git)

    with pytest.raises(update.GitUpdateError, match="stashed first"):
        _git(repo, "update-ref", "refs/remotes/origin/pub", "HEAD")        # what was rolled back is on origin too
        update.rollback()

    assert "FunUI: auto-stashed" in _git(repo, "stash", "list").stdout


def test_a_stash_is_disclosed_even_when_the_failure_is_not_a_gitupdateerror(repo, monkeypatch):
    """`_run_git` can raise something other than returning a failing
    CompletedProcess -- a hung `git fetch` timing out
    (subprocess.TimeoutExpired) on a slow or flaky network is the real case,
    exactly the kind of connection a rented GPU box has. A timeout (or anything
    else `subprocess.run` can raise) must still name the stash."""
    _git(repo, "commit", "--allow-empty", "-q", "-m", "second")
    (repo / "a.txt").write_text("uncommitted\n")

    real_run_git = update._run_git

    def fake_run_git(*args, **kwargs):
        if args and args[0] == "reset":
            raise subprocess.TimeoutExpired(cmd=["git", *args], timeout=120)
        return real_run_git(*args, **kwargs)

    monkeypatch.setattr(update, "_run_git", fake_run_git)

    with pytest.raises(update.GitUpdateError, match="stashed first"):
        _git(repo, "update-ref", "refs/remotes/origin/pub", "HEAD")        # what was rolled back is on origin too
        update.rollback()

    assert "FunUI: auto-stashed" in _git(repo, "stash", "list").stdout


def test_a_missing_requirement_is_installed_by_its_whole_line_so_a_pin_or_url_survives(repo, monkeypatch):
    (repo / "requirements.txt").write_text(
        "# comment\nnumpy\nzz_absent_pkg>=3.8,<3.9  # why\nzz_model @ https://example.com/zz_model.whl\n")
    monkeypatch.setattr(update, "_installed_version", lambda n: "1.0" if n == "numpy" else None)
    ran = []
    monkeypatch.setattr(update.subprocess, "run", lambda cmd, **k: ran.append(cmd) or subprocess.CompletedProcess(cmd, 0, "", ""))
    monkeypatch.setattr(update, "_pip_freeze", lambda: {"numpy": "1.26.4"})
    assert update.install_requirements()["ok"]
    assert [c[-1] for c in ran] == ["zz_absent_pkg>=3.8,<3.9", "zz_model @ https://example.com/zz_model.whl"]


def test_one_package_that_cannot_install_does_not_stop_the_others(repo, monkeypatch):
    (repo / "requirements.txt").write_text("zz_bad_url @ https://example.com/missing.whl\nzz_good_pkg\n")
    monkeypatch.setattr(update, "_installed_version", lambda n: None)
    ran = []

    def fake_run(cmd, **k):
        ran.append(cmd[-1])
        return subprocess.CompletedProcess(cmd, 1 if "zz_bad_url" in cmd[-1] else 0, "", "404 not found")

    monkeypatch.setattr(update.subprocess, "run", fake_run)
    monkeypatch.setattr(update, "_pip_freeze", lambda: {"numpy": "1.26.4"})
    out = update.install_requirements()
    assert ran == ["zz_bad_url @ https://example.com/missing.whl", "zz_good_pkg"], "the second still installs"
    assert out["ok"] is False and "zz_bad_url" in out["detail"] and "404 not found" in out["detail"]
    assert "zz_good_pkg" not in out["detail"].split("Could not install:")[1].split("\n")[0]


def test_a_branch_switch_installs_what_is_missing_even_when_the_requirements_file_did_not_change(repo, monkeypatch):
    _git(repo, "checkout", "-q", "-b", "other")
    (repo / "b.txt").write_text("x\n")
    _git(repo, "add", "b.txt")
    _git(repo, "commit", "-q", "-m", "other")
    _git(repo, "checkout", "-q", "main")
    called = []
    monkeypatch.setattr(update, "install_requirements", lambda: called.append(1) or {"ok": True})
    update.checkout("other", pull_after=False, install_deps=True)
    assert called, "the switch itself must check for missing packages"


def test_a_spacy_model_that_does_not_load_is_downloaded_on_the_switch(repo, monkeypatch):
    (repo / "requirements.txt").write_text("spacy>=3.8,<3.9\nen_core_web_sm @ https://example.com/m.whl\n")
    monkeypatch.setattr(update, "_installed_version", lambda n: "3.8.0")
    ran = []
    monkeypatch.setattr(update, "_spacy_model_loads", lambda: bool(ran) and ran[-1] == ["spacy", "download", "en_core_web_sm"])
    monkeypatch.setattr(update.subprocess, "run", lambda cmd, **k: ran.append(cmd[-3:]) or subprocess.CompletedProcess(cmd, 0, "", ""))
    monkeypatch.setattr(update, "_pip_freeze", lambda: {"numpy": "1.26.4"})
    assert update.install_requirements()["ok"]
    assert ran[-1] == ["spacy", "download", "en_core_web_sm"]


def test_an_install_pins_every_installed_package_so_nothing_already_here_moves(repo, monkeypatch):
    (repo / "requirements.txt").write_text("zz_new_pkg\n")
    monkeypatch.setattr(update, "_installed_version", lambda n: None)
    seen = {}

    def fake_run(cmd, **k):
        if "-c" in cmd:
            seen["constraints"] = open(cmd[cmd.index("-c") + 1]).read()
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(update.subprocess, "run", fake_run)
    monkeypatch.setattr(update, "_pip_freeze", lambda: {"numpy": "1.26.4", "torch": "2.9.0"})
    assert update.install_requirements()["ok"]
    assert "numpy==1.26.4" in seen["constraints"] and "torch==2.9.0" in seen["constraints"]


def test_a_package_older_than_asked_for_is_named_and_left_alone(repo, monkeypatch):
    (repo / "requirements.txt").write_text("zz_old_pkg>=2.0\n")
    monkeypatch.setattr(update, "_installed_version", lambda n: "1.0")
    monkeypatch.setattr(update.subprocess, "run", lambda *a, **k: pytest.fail("nothing is installed"))
    out = update.install_requirements()
    assert out["ok"] and not out["ran"] and [tuple(x) for x in out["older"]] == [("zz_old_pkg", "1.0", ">=2.0")]


def test_an_unreadable_installed_list_installs_nothing(repo, monkeypatch):
    (repo / "requirements.txt").write_text("zz_new_pkg\n")
    monkeypatch.setattr(update, "_installed_version", lambda n: None)
    ran = []
    monkeypatch.setattr(update.subprocess, "run", lambda cmd, **k: ran.append(cmd) or subprocess.CompletedProcess(cmd, 0, "", ""))
    monkeypatch.setattr(update, "_pip_freeze", lambda: {})
    out = update.install_requirements()
    assert out["ok"] is False and ran == []


def test_v5_has_its_codename_and_so_does_every_major_with_one():
    from core import update as update_mod
    assert update_mod.funui_codename("5.0.0") == "Classy Chopper"
    assert update_mod.funui_codename("6.0.0-dev") == "Dulcet Daffodil"
    assert update_mod.funui_codename("4.2.1") == "Blinding Blackout"
    assert update_mod.funui_codename("9.0.0") == "", "an unnamed major says nothing rather than guessing"


def test_requirement_lists_follow_includes_once(tmp_path):
    from core import update
    (tmp_path / "a.txt").write_text("aiohttp\n-r b.txt\n")
    (tmp_path / "b.txt").write_text("torch  # floor-free\n-r a.txt\n")
    (tmp_path / "top.txt").write_text("-r a.txt\n-r b.txt\n")
    names = [update.parse_requirement(l)[0] for l in update.requirement_lines(tmp_path / "top.txt") if update.parse_requirement(l)]
    assert names == ["aiohttp", "torch"]


def test_the_three_lists_split_as_promised():
    from core import update
    root = update.REPO_ROOT / "requirements"
    names = lambda f: {update.parse_requirement(l)[0] for l in update.requirement_lines(root / f) if update.parse_requirement(l)}
    assert "torch" not in names("ui.txt")
    assert "torch" in names("backend.txt")
    assert names("bundle.txt") == names("ui.txt") | names("backend.txt")


def test_the_branch_list_puts_release_lines_first(repo):
    for b in ("milestone", "stable", "minor", "major", "odd"):
        _git(repo, "branch", b)
    _git(repo, "checkout", "-q", "stable")
    assert update._list_branches() == ["stable", "minor", "major", "milestone", "main", "odd"]



def test_a_branch_that_exists_only_here_is_switched_to_without_a_pull(repo):
    _git(repo, "checkout", "-q", "-b", "localonly")
    _git(repo, "checkout", "-q", "main")
    answer = update.checkout("localonly")                 # pull_after is the default: there is no origin to pull from
    assert answer["branch"] == "localonly" and update._current_branch() == "localonly"


def test_a_hung_git_is_a_named_error_on_a_clean_checkout(repo, monkeypatch):
    real = update.subprocess.run

    def hung(cmd, *a, **kw):
        if cmd[:2] == ["git", "fetch"]:
            raise update.subprocess.TimeoutExpired(cmd, 1)
        return real(cmd, *a, **kw)

    monkeypatch.setattr(update.subprocess, "run", hung)
    with pytest.raises(update.GitUpdateError, match="did not finish"):
        update.pull("main")


def test_update_on_a_branch_that_exists_only_here_is_a_plain_nothing_to_pull(repo, monkeypatch):
    monkeypatch.setattr(update, "_on_origin", lambda b: False)
    real = update._run_git
    monkeypatch.setattr(update, "_run_git", lambda *a, **k: real(*a, **k) if a[:1] != ("fetch",) else __import__("subprocess").CompletedProcess(a, 0, "", ""))
    answer = update.pull("main")
    assert answer["updated"] is False and "nothing to pull" in answer["output"]


# --- an upstream whose history was rewritten ----------------------------------

@pytest.fixture
def cloned(tmp_path, monkeypatch):
    """A clone of an origin whose history is then rewritten, so the clone cannot fast-forward."""
    bare = tmp_path / "origin.git"
    seed = tmp_path / "seed"
    seed.mkdir()
    _git(seed, "init", "-q", "-b", "main")
    for k, v in (("user.email", "t@example.com"), ("user.name", "T"), ("commit.gpgsign", "false")):
        _git(seed, "config", k, v)
    (seed / "a.txt").write_text("one\n")
    _git(seed, "add", "a.txt")
    _git(seed, "commit", "-q", "-m", "first")
    (seed / "b.txt").write_text("two\n")
    _git(seed, "add", "b.txt")
    _git(seed, "commit", "-q", "-m", "second")
    _git(tmp_path, "clone", "-q", "--bare", str(seed), str(bare))
    work = tmp_path / "work"
    _git(tmp_path, "clone", "-q", str(bare), str(work))
    for k, v in (("user.email", "t@example.com"), ("user.name", "T"), ("commit.gpgsign", "false")):
        _git(work, "config", k, v)
    monkeypatch.setattr(update, "REPO_ROOT", work)

    def rewrite(extra_file=None):
        _git(seed, "commit", "--amend", "-q", "-m", "second again")          # same content, another hash
        if extra_file:
            (seed / extra_file).write_text("upstream\n")
            _git(seed, "add", extra_file)
            _git(seed, "commit", "-q", "-m", "adds " + extra_file)
        _git(seed, "push", "-q", "--force", str(bare), "main")
    return work, rewrite


def test_a_rewritten_upstream_is_realigned_when_nothing_would_be_lost(cloned):
    cloned, rewrite = cloned
    rewrite()
    answer = update.pull("main")
    assert answer["realigned"] is True


def test_realigning_never_overwrites_a_file_of_the_persons_own(cloned):
    cloned, rewrite = cloned
    (cloned / "notes.txt").write_text("mine\n")
    rewrite("notes.txt")
    with pytest.raises(update.GitUpdateError, match="overwrite your own"):
        update.pull("main")
    assert (cloned / "notes.txt").read_text() == "mine\n"


def test_realigning_keeps_a_local_merge_commit(cloned):
    cloned, rewrite = cloned
    _git(cloned, "checkout", "-q", "-b", "side")
    (cloned / "s.txt").write_text("s\n")
    _git(cloned, "add", "s.txt")
    _git(cloned, "commit", "-q", "-m", "side")
    _git(cloned, "checkout", "-q", "main")
    _git(cloned, "merge", "--no-ff", "-q", "-m", "merge side", "side")
    rewrite()
    with pytest.raises(update.GitUpdateError, match="local commit"):
        update.pull("main")


def test_update_refuses_a_branch_name_that_is_no_branch_and_a_bare_commit(cloned):
    cloned, _rewrite = cloned
    with pytest.raises(update.GitUpdateError, match="not available"):
        update.pull("--orphan=zz")
    assert update._current_branch() == "main"
    _git(cloned, "checkout", "-q", "--detach")
    with pytest.raises(update.GitUpdateError, match="not on a branch"):
        update.pull("HEAD")
    assert all(not b.startswith("(") for b in update._list_branches())


def test_rollback_refuses_a_commit_no_other_copy_holds(repo):
    (repo / "a.txt").write_text("two\n")
    _git(repo, "commit", "-am", "mine")
    with pytest.raises(update.GitUpdateError, match="local commit"):
        update.rollback()
    assert (repo / "a.txt").read_text() == "two\n"


def test_an_ignored_file_of_the_person_is_not_overwritten_by_a_switch(repo):
    (repo / ".gitignore").write_text("app.cfg\n")
    _git(repo, "add", ".gitignore")
    _git(repo, "commit", "-m", "ignore")
    main = _git(repo, "rev-parse", "--abbrev-ref", "HEAD").stdout.strip()
    _git(repo, "checkout", "-q", "-b", "other")
    (repo / "app.cfg").write_text("theirs\n")
    _git(repo, "add", "-f", "app.cfg")
    _git(repo, "commit", "-m", "tracks it")
    _git(repo, "checkout", "-q", main)
    (repo / "app.cfg").write_text("MINE\n")
    with pytest.raises(update.GitUpdateError, match="ignored file"):
        update.checkout("other", pull_after=False, install_deps=False)
    assert (repo / "app.cfg").read_text() == "MINE\n"


def test_an_ignored_file_is_safe_when_the_target_branch_is_only_on_origin(repo):
    (repo / ".gitignore").write_text("app.cfg\n")
    _git(repo, "add", ".gitignore")
    _git(repo, "commit", "-m", "ignore")
    main = _git(repo, "rev-parse", "--abbrev-ref", "HEAD").stdout.strip()
    _git(repo, "checkout", "-q", "-b", "tmp")
    (repo / "app.cfg").write_text("theirs\n")
    _git(repo, "add", "-f", "app.cfg")
    _git(repo, "commit", "-m", "tracks it")
    _git(repo, "update-ref", "refs/remotes/origin/far", "HEAD")
    _git(repo, "checkout", "-q", main)
    _git(repo, "branch", "-D", "tmp")
    (repo / "app.cfg").write_text("MINE\n")
    with pytest.raises(update.GitUpdateError, match="ignored file"):
        update._ignored_clash("far")


def test_a_tag_with_a_branch_name_does_not_rename_the_branch(repo):
    main = _git(repo, "rev-parse", "--abbrev-ref", "HEAD").stdout.strip()
    _git(repo, "tag", main)
    assert main in update._list_branches()
    assert not any(b.startswith("heads/") for b in update._list_branches())


def test_packages_installed_from_downloaded_files_are_read_with_their_versions(monkeypatch):
    """The installer downloads the wheels itself; `pip freeze` names those by file, with no version."""
    import subprocess
    def run(cmd, **_):
        listed = "torch==2.9.0+cu128\ntqdm==4.67.1\n" if "list" in cmd else "torch @ file:///tmp/w/torch.whl\ntqdm @ file:///tmp/w/tqdm.whl\n"
        return subprocess.CompletedProcess(cmd, 0, listed, "")
    monkeypatch.setattr(update.subprocess, "run", run)
    assert update._pip_freeze() == {"torch": "2.9.0+cu128", "tqdm": "4.67.1"}


@pytest.mark.parametrize("installed, index", [({"torch": "2.11.0+cu128"}, "cu128"), ({"torch": "2.11.0+cpu"}, "cpu"), ({"torch": "2.11.0+rocm6.4"}, "rocm6.4"),
                                              ({"torch": "2.11.0"}, None), ({}, None), ({"torch": "2.11.0+cu128", "torchvision": "0.26.0+cu128"}, None)])
def test_a_missing_torchvision_is_looked_for_where_the_torch_came_from(installed, index):
    assert update._torch_index(installed) == (["--extra-index-url", f"https://download.pytorch.org/whl/{index}"] if index else [])


def test_the_reason_of_a_failed_install_is_the_line_pip_gave_for_it():
    said = "Collecting zz\nERROR: Could not find a version that satisfies the requirement zz (from versions: none)\nERROR: No matching distribution found for zz\n[notice] A new release of pip is available"
    assert update.pip_reason(said) == "No matching distribution found for zz"
    assert "could not be reached" in update.pip_reason("WARNING: Retrying ... NewConnectionError('...')\n" + said)
    assert update.pip_reason("Usage: pip\n\noption --progress-bar: invalid choice: 'raw'") == "option --progress-bar: invalid choice: 'raw'"
    assert update.pip_reason("") == "pip gave no reason"


@pytest.mark.parametrize("version, known", [("24.0", False), ("23.3.2", False), ("24.1", True), ("26.0b1", True), (None, False)])
def test_an_old_pip_is_not_asked_for_a_progress_it_does_not_know(monkeypatch, version, known):
    monkeypatch.setattr(update, "_installed_version", lambda n: version)
    assert bool(update.raw_progress()) is known


def test_only_a_new_file_that_stands_in_the_way_is_set_aside(repo):
    here = _git(repo, "rev-parse", "--abbrev-ref", "HEAD").stdout.strip()
    _git(repo, "checkout", "-q", "-b", "holds-one")
    (repo / "in the way.txt").write_text("theirs\n")
    _git(repo, "add", "-A"), _git(repo, "commit", "-qm", "one more")
    _git(repo, "checkout", "-q", here)
    (repo / "in the way.txt").write_text("mine\n")
    (repo / "my notes.txt").write_text("stay\n")
    assert "new files" in update._stash_if_dirty("testing", "holds-one")
    assert (repo / "my notes.txt").exists() and not (repo / "in the way.txt").exists()
    _git(repo, "stash", "pop")
    assert (repo / "in the way.txt").read_text() == "mine\n"


def test_a_restart_leaves_out_what_the_code_on_disk_does_not_know(tmp_path):
    from core.restart import known_only
    now = ["ui", "--port", "8189", "--remote", "8443", "--address=my.name", "--xverbose", "--no-browser"]
    assert known_only(now, "client") == now and known_only(["--rem", "8443", "--always-key"], "backend") == ["--rem", "8443", "--always-key"]
    assert known_only(["ssh", "root@box", "-p", "2222", "-i", "key"], "client") == ["ssh", "root@box", "-p", "2222", "-i", "key"]
    (tmp_path / "client").mkdir()
    (tmp_path / "client" / "__main__.py").write_text('ui.add_argument("--port", type=int)\nui.add_argument("--no-browser")\n')
    assert known_only(now, "client", tmp_path) == ["ui", "--port", "8189", "--no-browser"]
    assert known_only(now, "elsewhere", tmp_path) == now


def test_a_backend_that_moves_to_an_older_commit_stays_whole_when_the_disk_fills_up(cloned, monkeypatch):
    from backend.codemove import move_code
    work, _rewrite = cloned
    seed = work.parent / "seed"
    older = _git(seed, "rev-parse", "HEAD").stdout.strip()
    (seed / "a.txt").write_text("newer\n")
    _git(seed, "commit", "-aqm", "third"), _git(seed, "push", "-q", str(work.parent / "origin.git"), "main")
    real = update._run_git
    monkeypatch.setattr(update, "_run_git", lambda *a, **kw: (work / "a.txt").write_text("half") and subprocess.CompletedProcess(a, 128, "", "error: No space left on device")
                        if a[0] == "reset" else real(*a, **kw))
    with pytest.raises(update.GitUpdateError, match="No space left"):
        move_code("main", older)
    monkeypatch.setattr(update, "_run_git", real)
    assert not update._is_dirty(untracked=False) and (work / "a.txt").read_text() == "newer\n"
    assert move_code("main", older)["after"] in older


def test_a_branch_origin_does_not_have_is_told_apart_from_one_that_is_up_to_date(cloned):
    work, _rewrite = cloned
    assert update.status()["on_origin"] is True
    _git(work, "checkout", "-q", "-b", "mine")
    assert update.status()["on_origin"] is False
    assert update.pull("mine")["on_origin"] is False
    _git(work, "checkout", "-q", "--detach")
    assert update.status()["on_origin"] is False


@pytest.mark.parametrize("how", ["pull", "checkout", "rollback"])
def test_a_disk_that_fills_up_leaves_the_old_code_whole_and_the_next_try_works(cloned, tmp_path, monkeypatch, how):
    work, _rewrite = cloned
    seed = tmp_path / "seed"
    (seed / "a.txt").write_text("newer\n")
    (seed / "new.txt").write_text("new\n")
    _git(seed, "add", "-A"), _git(seed, "commit", "-q", "-m", "third"), _git(seed, "branch", "other")
    _git(seed, "push", "-q", str(tmp_path / "origin.git"), "main", "other")
    _git(work, "fetch", "-q")
    if how == "rollback":
        _git(work, "merge", "-q", "--ff-only", "origin/main")
        _git(work, "reset", "-q", "--hard", "HEAD~1")                       # one step back; its undo goes forward again
    (work / "mine.txt").write_text("mine\n")
    act = {"pull": lambda: update.pull("main"), "checkout": lambda: update.checkout("other"), "rollback": update.rollback}[how]
    real, before = update._run_git, update._current_commit()

    def full(*args, **kw):
        if args[0] in ("merge", "reset") or args[:2] == ("checkout", "other"):
            (work / "new.txt").write_text("ha")
            (work / "a.txt").write_text("half")
            return subprocess.CompletedProcess(args, 128, "", "error: unable to write file new.txt: No space left on device")
        return real(*args, **kw)
    monkeypatch.setattr(update, "_run_git", full)
    with pytest.raises(update.GitUpdateError, match="No space left"):
        act()
    monkeypatch.setattr(update, "_run_git", real)
    assert update._current_commit() == before and not update._is_dirty(untracked=False)
    assert (work / "a.txt").read_text() == "one\n" and not (work / "new.txt").exists() and (work / "mine.txt").read_text() == "mine\n"
    act()
    assert (work / "a.txt").read_text() == "newer\n" and (work / "new.txt").read_text() == "new\n"
