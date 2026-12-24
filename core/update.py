"""Git pull / branch switch for the FunUI repo.

This has been switching branches on real rentals for months, and every one of its refusals -- no git on PATH, not a
checkout, a dirty tree, a branch that exists on neither side -- is a lesson that cost somebody an afternoon, so it is
kept as proven plumbing.

It is core rather than a module because it is about the INSTALL, not about a
feature: no module can announce the thing that updates every module.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import threading
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
_BRANCH_PRIORITY = ("stable", "minor", "major", "milestone")


GIT_LOCK = threading.Lock()      # one git job on this checkout at a time: the status fetch, requirements, pull, checkout and rollback


def serialised(fn, *args, **kw):
    """Run `fn` while no other git job of this process runs (the routes of core and of the client share this one lock)."""
    with GIT_LOCK:
        return fn(*args, **kw)


class GitUpdateError(RuntimeError):
    pass


def _run_git(*args: str, timeout: int = 120) -> subprocess.CompletedProcess[str]:
    if not shutil.which("git"):
        raise GitUpdateError("git not found on PATH.")
    if not (REPO_ROOT / ".git").exists():
        raise GitUpdateError("FunUI is not a git checkout (no .git directory).")
    try:
        return subprocess.run(
            ["git", *args],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        raise GitUpdateError(f"git {args[0] if args else ''} did not finish in {timeout} s: check the connection and try again.") from None


def funui_version() -> str:
    """The app version from the VERSION file at the repo root (shown in Settings ▸ About)."""
    try:
        return (REPO_ROOT / "VERSION").read_text(encoding="utf-8").strip()
    except OSError:
        return ""


# Adjective + plant sharing an initial, advancing alphabetically. Keyed by MAJOR, so
# every 3.x release ships under one name.
CODENAMES = {
    "3": "Auspicious Asparagus",
    "4": "Blinding Blackout",
    "5": "Classy Chopper",
    "6": "Dulcet Daffodil",
}


def funui_codename(version: str = "") -> str:
    """Codename for `version` (default: the installed one); "" when its major has none."""
    major = (version or funui_version()).split(".", 1)[0].strip()
    return CODENAMES.get(major, "")


def _current_branch() -> str:
    proc = _run_git("rev-parse", "--abbrev-ref", "HEAD")
    if proc.returncode != 0:
        raise GitUpdateError((proc.stderr or proc.stdout or "git rev-parse failed").strip())
    return (proc.stdout or "").strip()


def _current_commit() -> str:
    proc = _run_git("rev-parse", "--short", "HEAD")
    if proc.returncode != 0:
        raise GitUpdateError((proc.stderr or proc.stdout or "git rev-parse failed").strip())
    return (proc.stdout or "").strip()


def same_commit(a: str, b: str) -> bool:
    """Whether two commit names mean the same one: each copy of the repo shortens them to a length of its own."""
    a, b = str(a or ""), str(b or "")
    return a == b or (min(len(a), len(b)) >= 4 and (a.startswith(b) or b.startswith(a)))


def _is_dirty(untracked: bool = True) -> bool:
    """Changes git would have to carry. `untracked=False` counts only changed tracked files: a log or a script of the
    person's own in the folder never blocks an update (a fast-forward leaves untracked files alone)."""
    proc = _run_git("status", "--porcelain", *(() if untracked else ("--untracked-files=no",)))
    if proc.returncode != 0:
        raise GitUpdateError((proc.stderr or "git status failed").strip())
    return bool((proc.stdout or "").strip())


def _names(*command: str) -> set:
    """The file names a git command lists, one a line."""
    return set((_run_git("-c", "core.quotepath=off", *command).stdout or "").splitlines()) - {""}


def _move(target: str, *command: str) -> subprocess.CompletedProcess[str]:
    """A git command that brings the files of `target`. One that fails halfway (a full disk) leaves everything as it was, so the running code is never
    a mix of two versions and the next Update can start: new files are taken away and changed ones put back. The tree is clean before."""
    own = _names("ls-files", "--others")
    proc = _run_git(*command)
    if proc.returncode != 0:
        for name in (_names("ls-files", "--others") - own) & _names("ls-tree", "-r", "--name-only", target):
            (REPO_ROOT / name).unlink(missing_ok=True)
        if _is_dirty(untracked=False):
            _run_git("checkout", "--force", "HEAD", "--", ".")
    return proc


def _stash_if_dirty(context: str, target: str) -> str | None:
    """Auto-stash local changes rather than refuse, for the two actions where
    they are almost always incidental to what was just asked for -- a rollback
    or a branch switch, not "I was in the middle of something on THIS branch"
    the way a plain update is. Returns the stash's own message if one was
    made, so the caller can say so: an auto-stash nobody is told about is a
    silent discard the first time someone goes looking for the change and it
    is not where they left it.

    A new file of the person's own stays where it is: git leaves it alone. Only
    when `target` holds a file of the same name do the new files go too (`-u`).
    """
    new = _names("ls-files", "--others", "--exclude-standard") & _names("ls-tree", "-r", "--name-only", target)
    if not new and not _is_dirty(untracked=False):
        return None
    # Named plainly, including "new files" rather than just "changes": `-u`
    # sweeps up anything untracked too, which reads very differently from an
    # edit to a file already in the repo, and this message is the one place
    # that gets shown -- in the UI, and in `git stash list` for anyone who
    # goes looking on the command line instead.
    message = f"FunUI: auto-stashed{' (incl. new files)' if new else ''} before {context}"
    only = ("--", *(f":(literal){name}" for name in sorted(new))) if new and not _is_dirty(untracked=False) else ()       # nothing else has to move
    proc = _run_git("stash", "push", *(("-u",) if new else ()), "-m", message, *only)
    if proc.returncode != 0:
        raise GitUpdateError((proc.stderr or proc.stdout or "git stash failed").strip())
    return message


def _disclosing(stashed: str | None, work):
    """Run `work`, and if ANYTHING it raises escapes, make sure the stash is
    named in what gets reported -- whatever failed, however far past the
    stash it happened, whatever kind of exception it came out as.

    The body of both checkout() and rollback() runs under it, including the pull() that
    checkout(pull_after=True) calls and the `git reset --hard` of rollback(). `_run_git` can
    also raise `subprocess.TimeoutExpired` (a hung `git fetch` on a slow or flaky network, as
    on a rented GPU box) or, in principle, anything else `subprocess.run` can throw, and none of
    those is a `GitUpdateError`, so a narrower catch would lose the stash disclosure for them.
    Catching broadly here also means an unexpected failure comes back
    as a clean, named `GitUpdateError` (a 400 the UI can show) instead of an
    unhandled exception (a bare 500 in `core/routes.py`'s generic handler) --
    which is what every OTHER failure path in this file already does by
    converting a bad `returncode` to `GitUpdateError` itself; this just
    covers the exceptions `_run_git` can raise instead of returning.
    """
    if not stashed:
        return work()
    try:
        return work()
    except Exception as exc:
        raise GitUpdateError(
            f'{exc if isinstance(exc, GitUpdateError) else f"{type(exc).__name__}: {exc}"}'
            f'\n\n(Local changes were stashed first, before this failed: '
            f'"{stashed}". They are still there -- git stash pop to get them '
            f'back.)') from exc


def _ahead_behind(branch: str) -> tuple[int, int]:
    proc = _run_git("rev-list", "--left-right", "--count", f"HEAD...origin/{branch}")
    if proc.returncode != 0:
        return 0, 0
    parts = (proc.stdout or "").strip().split()
    if len(parts) != 2:
        return 0, 0
    try:
        return int(parts[0]), int(parts[1])
    except ValueError:
        return 0, 0


def _unique_local_commits(branch: str) -> list[str]:
    """Local commits with no patch-equivalent upstream - i.e. real work that a reset
    would destroy. `git cherry` marks those "+" and marks "-" the ones whose CONTENT is
    already upstream under a different hash, which is exactly what a rewritten history
    leaves behind."""
    proc = _run_git("cherry", f"origin/{branch}", branch)
    if proc.returncode != 0:
        return ["<unknown>"]  # can't prove it's safe → treat as if there were local work
    unique = [ln[2:].strip() for ln in (proc.stdout or "").splitlines() if ln.startswith("+")]
    merges = _run_git("rev-list", "--merges", f"origin/{branch}..{branch}")        # `git cherry` skips merge commits, which can carry hand edits
    if merges.returncode != 0:
        return unique or ["<unknown>"]
    return unique + [ln.strip() for ln in (merges.stdout or "").splitlines() if ln.strip()]


def _ignored_clash(ref: str) -> None:
    """Refuse when an ignored file of the person's sits where `ref` tracks a file: git would overwrite it without a word and a stash does not hold ignored files."""
    for cand in (f"refs/heads/{ref}", f"refs/remotes/origin/{ref}"):      # a branch name: the local one, else origin's copy
        if _run_git("rev-parse", "--verify", "--quiet", cand).returncode == 0:
            ref = cand
            break
    mine = _run_git("ls-files", "--others", "--ignored", "--exclude-standard")
    theirs = _run_git("ls-tree", "-r", "--name-only", ref)
    if mine.returncode != 0 or theirs.returncode != 0:
        raise GitUpdateError("Your own ignored files could not be compared with the target, so nothing was changed.")
    clash = sorted((set((mine.stdout or "").split("\n")) & set((theirs.stdout or "").split("\n"))) - {""})
    if clash:
        raise GitUpdateError(f"Your own ignored file(s) {', '.join(clash[:5])} would be overwritten. Move them first.")


def _list_branches() -> list[str]:
    proc = _run_git("for-each-ref", "--format=%(refname)", "refs/heads", "refs/remotes")      # full names: a tag of the same name cannot shorten a branch into "heads/x"
    if proc.returncode != 0:
        raise GitUpdateError((proc.stderr or "git branch listing failed").strip())
    names: set[str] = set()
    for raw in (proc.stdout or "").splitlines():
        line = raw.strip()
        if line.startswith("refs/heads/"):
            names.add(line[len("refs/heads/"):])
        elif line.startswith("refs/remotes/origin/"):
            name = line[len("refs/remotes/origin/"):]
            if name and name != "HEAD":
                names.add(name)                              # another remote's branches are not ones to switch to here
    ordered = [b for b in _BRANCH_PRIORITY if b in names]
    rest = sorted(b for b in names if b not in _BRANCH_PRIORITY)
    return ordered + rest


def _ref_of(branch: str) -> str:
    """What a switch to `branch` checks out: the local one, or origin's when there is none here yet."""
    return branch if _run_git("rev-parse", "--verify", "-q", f"refs/heads/{branch}").returncode == 0 else f"origin/{branch}"


def _on_origin(branch: str) -> bool:
    """Whether origin has this branch (one that exists only here has nothing to pull)."""
    return _run_git("rev-parse", "--verify", "-q", f"refs/remotes/origin/{branch}").returncode == 0


def rollback_target() -> dict | None:
    """The commit the current branch pointed to before its last move (an Update or a Roll back),
    read from the branch's own reflog rather than a separate state file: git already records
    exactly this. None if there is no prior entry (a fresh clone or branch) or it hasn't moved."""
    branch = _current_branch()
    if not branch or branch == "HEAD":
        return None
    # The branch's own reflog, not HEAD's: HEAD's also records Switch branch, and resetting this branch to
    # where HEAD stood before a switch would drag it onto another branch's commit.
    proc = _run_git("rev-parse", "--verify", "--quiet", f"refs/heads/{branch}@{{1}}")
    if proc.returncode != 0:
        return None
    commit = proc.stdout.strip()
    if not commit or commit.startswith(_current_commit()):
        return None
    subject = _run_git("log", "-1", "--format=%s", commit)
    version = _run_git("show", f"{commit}:VERSION")              # "" for a commit from before the file existed
    return {"commit": commit, "subject": (subject.stdout or "").strip(), "branch": branch,
            "version": (version.stdout or "").strip() if version.returncode == 0 else ""}


def rollback() -> dict:
    """Hard-reset the current branch to where it stood before its last move -- undoes the most recent Update. A dirty tree
    is auto-stashed rather than refused (see _stash_if_dirty) -- local changes sitting around
    right before a deliberate "undo the last update" are almost never the point of doing it,
    and `git stash` is nothing is silently discarded, only moved somewhere it can be found
    again. Does NOT reinstall requirements for the commit being rolled back to -- an update
    that changed dependencies and turned out bad may need `pip install -r requirements.txt`
    run by hand after rolling back the code; automatically reversing a pip install is its own
    can of worms (downgrades can break OTHER already-installed packages) and out of scope
    here.

    The target is read BEFORE stashing, not after: `git stash push` writes its
    own HEAD reflog entry, so stashing first shifts what `HEAD@{1}` means --
    it silently manufactured a rollback target out of the stash's own move on
    a repo that had none, and shifted a real one to point at the wrong commit
    everywhere else.
    """
    target = rollback_target()
    if target is None:
        raise GitUpdateError("Nothing to roll back to.")
    lost = _run_git("rev-list", f"{target['commit']}..HEAD", "--not", "--remotes")      # commits no other copy holds: a reset would leave only the reflog
    own = [ln for ln in (lost.stdout or "").split() if ln] if lost.returncode == 0 else ["<unknown>"]
    if own:
        raise GitUpdateError(f"This checkout has {len(own)} local commit(s) that are not on origin; rolling back would drop them. Push or move them first.")
    _ignored_clash(target["commit"])
    stashed = _stash_if_dirty("rolling back", target["commit"])

    def _do():
        before = _current_commit()
        reset = _move(target["commit"], "reset", "--hard", target["commit"])
        if reset.returncode != 0:
            raise GitUpdateError((reset.stderr or reset.stdout or "git reset failed").strip())
        return {"branch": _current_branch(), "before": before, "after": _current_commit()}

    result = _disclosing(stashed, _do)
    if stashed:
        result["stashed"] = stashed
    return result


def status(*, remote: bool = True) -> dict:
    """Current branch, switchable branches, and update availability.

    `remote=False` answers from the checkout alone. Everything except ahead and
    behind is local and instant; the fetch is the only part that touches the
    network, and on a machine that cannot reach the remote it is the only part
    that can hang. The app asks twice -- once without, to have something to draw,
    then once with.

    The fetch gets a short timeout of its own for the same reason: the default
    120s is a spinner nobody waits out, and a failed fetch already has an honest
    answer (`fetch_ok: false`, "this may be out of date").
    """
    try:
        branch = _current_branch()
        commit = _current_commit()
        dirty = _is_dirty(untracked=False)          # what an update refuses: a file of the person's own beside the code does not count
        branches = _list_branches()
        fetch_ok = False
        if remote:
            try:
                fetch = _run_git("fetch", "--prune", "origin", timeout=20)
                fetch_ok = fetch.returncode == 0
            except (subprocess.TimeoutExpired, GitUpdateError, OSError):       # a hung or missing git: the honest answer is "may be out of date"
                fetch_ok = False
        ahead, behind = _ahead_behind(branch) if fetch_ok and branch != "HEAD" else (0, 0)
        return {
            "ok": True,
            "version": funui_version(),
            "codename": funui_codename(),
            "branch": branch,
            "commit": commit,
            "dirty": dirty,
            "branches": branches,
            "ahead": ahead,
            "behind": behind,
            "fetch_ok": fetch_ok,
            "on_origin": branch != "HEAD" and _on_origin(branch),
            "checked_remote": bool(remote),
            "repo": str(REPO_ROOT),
            "rollback_target": rollback_target(),
        }
    except GitUpdateError as e:
        return {"ok": False, "version": funui_version(),
                "codename": funui_codename(), "detail": str(e)}


REQUIREMENTS = "requirements.txt"


def _requirements_file():
    """Which list this install keeps: the install scripts record it (app, backend or both); a checkout keeps the bundle."""
    import json
    import os
    chosen = os.environ.get("FUNUI_REQUIREMENTS")
    if not chosen:
        try:
            chosen = json.loads((Path.home() / ".funui" / "install.json").read_text()).get("requirements")
        except (OSError, ValueError, AttributeError):
            chosen = None
    path = REPO_ROOT / (chosen or REQUIREMENTS)
    if path.is_file():
        return path
    if chosen and chosen != REQUIREMENTS:
        return path                      # this install's own list is missing on this branch: say so, never fall back to the full list (torch)
    return REPO_ROOT / REQUIREMENTS


def default_requirements(role: str) -> None:
    """A process with no recorded install says what it is, so Update installs only its own list: the app alone
    ("ui") never pulls torch, the backend alone ("backend") never pulls the app's. Installs that recorded a
    list in install.json (and an explicit FUNUI_REQUIREMENTS) keep theirs."""
    import json
    import os
    lists = {"ui": "requirements/ui.txt", "backend": "requirements/backend.txt"}
    if os.environ.get("FUNUI_REQUIREMENTS") not in (None, "", *lists.values()):
        return                                         # chosen by hand; another role's default (inherited) is replaced
    try:
        if json.loads((Path.home() / ".funui" / "install.json").read_text()).get("requirements"):
            return
    except (OSError, ValueError, AttributeError):
        pass
    os.environ["FUNUI_REQUIREMENTS"] = lists[role]


def requirement_lines(path, seen=None):
    """Every line of a requirements file, with `-r other.txt` includes followed (once each)."""
    seen = set() if seen is None else seen
    path = Path(path)
    key = str(path.resolve())
    if key in seen or not path.is_file():
        return []
    seen.add(key)
    out = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        bare = line.split("#", 1)[0].strip()
        if bare.startswith("-r ") or bare.startswith("--requirement "):
            out.extend(requirement_lines(path.parent / bare.split(None, 1)[1].strip(), seen))
        else:
            out.append(line)
    return out


def parse_requirement(line: str):
    """(name, specifier) for one requirements line, or None for a blank/comment.

    Deliberately small: FunUI's requirements are plain names with at most a version floor.
    Anything with an environment marker or a URL is handed back name-only, which makes it
    "install if absent" and never a reason to touch what is already there.
    """
    text = (line or "").split("#", 1)[0].strip()
    if not text or text.startswith("-"):
        return None
    text = text.split(";", 1)[0].strip()          # drop environment markers
    if not text:
        return None
    m = re.match(r"^([A-Za-z0-9._-]+)\s*(\[[^\]]*\])?\s*(.*)$", text)
    if not m:
        return None
    return m.group(1), (m.group(3) or "").strip()


def _installed_version(name: str):
    """Installed version of `name` in THIS interpreter, or None. FunUI's own interpreter is the one asked,
    so importlib.metadata already sees the right environment - no pip subprocess needed."""
    try:
        from importlib import metadata
        return metadata.version(name)
    except Exception:  # noqa: BLE001
        return None


def requirement_status() -> dict:
    """{"missing": [name], "below_floor": [(name, have, spec)], "present": [name]}.

    `below_floor` is REPORTED, never acted on. Upgrading a package the rest of the install is
    already built against is how a working install stops working: torch, numpy, transformers
    and the compiled extensions on top of them do not survive being moved underneath.
    Deciding to upgrade is the user's call, with the command in hand.
    """
    req = _requirements_file()
    out = {"missing": [], "below_floor": [], "present": []}
    if not req.is_file():
        return out
    try:
        lines = requirement_lines(req)
    except OSError:
        return out
    for line in lines:
        parsed = parse_requirement(line)
        if parsed is None:
            continue
        name, spec = parsed
        have = _installed_version(name)
        if have is None:
            out["missing"].append(name)
            # what pip is given: the line itself, so a version pin or a URL (spaCy's model is not on PyPI) survives
            out.setdefault("install", []).append(line.split("#", 1)[0].split(";", 1)[0].strip())
            continue
        out["present"].append(name)
        if spec and not _satisfies(have, spec):
            out["below_floor"].append((name, have, spec))
    return out


def above_cap(name: str, spec: str) -> bool:
    """True when `name` is installed at a version its specifier rules out and the specifier has a "<" limit (a release known not to work)."""
    have = _installed_version(name)
    if not (have and spec and "<" in spec):
        return False
    try:
        from packaging.specifiers import SpecifierSet
        from packaging.version import Version
        return any(s.operator in ("<", "<=") and Version(have) not in s for s in SpecifierSet(spec))      # only a "<" limit counts; a package below its floor is another matter
    except Exception:  # noqa: BLE001
        return False


def _satisfies(have: str, spec: str) -> bool:
    """Whether `have` meets `spec`. Unknown/unparseable -> True, because the fallback of a
    false "outdated" is a warning about a package that is fine."""
    try:
        from packaging.specifiers import SpecifierSet
        from packaging.version import Version
        return Version(have) in SpecifierSet(spec)
    except Exception:  # noqa: BLE001
        return True


def _spacy_model_loads() -> bool:
    """Whether spaCy can load its English model, checked in a fresh interpreter: this process may
    already hold an older spaCy. False when spaCy is not installed at all."""
    try:
        proc = subprocess.run([sys.executable, "-c", "import spacy; spacy.load('en_core_web_sm')"],
                              capture_output=True, timeout=180)
    except (subprocess.TimeoutExpired, OSError):
        return False
    return proc.returncode == 0


def install_requirements(timeout: int = 900) -> dict:
    """Install ONLY the requirements that are absent. Never upgrades anything.

    `sys.executable`, never a bare `pip`: FunUI is usually in a venv, and the pip on PATH
    belongs to whatever else is on it. Installing into the wrong environment succeeds loudly
    and changes nothing.

    A package that is present but below a version floor is reported, not moved. `pip install
    -r requirements.txt` would upgrade it - and on a rental full of compiled extensions
    (torch, comfy-kitchen, comfy-aimdo, onnxruntime, opencv) a numpy or transformers bump
    underneath them does not raise. It segfaults, or corrupts memory, hours later, with
    nothing in the log connecting it to the update that caused it.

    Never raises. A failed install must not turn a completed update into an error - the code
    IS updated by this point, and the remedy is a command the user can run.
    """
    req = _requirements_file()
    if not req.is_file():
        return {"ran": False, "ok": True, "detail": "no requirements.txt in this checkout"}
    status = requirement_status()
    floor_note = ""
    if status["below_floor"]:
        floor_note = ("Present but older than FunUI asks for, and LEFT ALONE - upgrading a "
                      "package the rest of the install is built against is not something an "
                      "update should do behind you:\n"
                      + "\n".join(f"  {n}: have {h}, wants {sp}"
                                   for n, h, sp in status["below_floor"])
                      + f"\n\nTo do it yourself:\n  {sys.executable} -m pip install -r {req}")
        from . import log
        log.warning("Update", floor_note)
    # The spaCy model is a package the metadata can see even when it does not load (a half-finished
    # install, a model built for another spaCy). Presence is judged by loading it, when spaCy is here.
    model_broken = ("en_core_web_sm" in status["present"] and _installed_version("spacy") is not None
                    and not _spacy_model_loads())
    if not status["missing"] and not model_broken:
        return {"ran": False, "ok": True, "changed": [], "older": status["below_floor"],
                "detail": ("Nothing to install - every requirement is already present."
                           + (f"\n\n{floor_note}" if floor_note else ""))}

    before = _pip_freeze()
    # One pip call per absent requirement, never `-r requirements.txt` (that would upgrade anything
    # below its floor). Separate calls, because one call is all-or-nothing: a single package that
    # cannot install (a model URL that is unreachable, a wheel missing for this Python) used to
    # stop every other one from installing too. Dependencies are resolved normally: a new package
    # with nothing under it is not installed, it is broken. The freeze diff says whether anything
    # already present moved as a result.
    if not before:
        return {"ran": False, "ok": False, "older": status["below_floor"],
                "detail": "Could not read the installed packages, so nothing is installed (an install could move them). "
                          f"Run it yourself: {sys.executable} -m pip install <the missing packages>"}
    return {**_constrained(before, lambda path: _install_each(status, path, before, floor_note, timeout, model_broken)), "older": status["below_floor"]}


def _constrained(before, run):
    """`run(constraints_path)` with every installed package held at its version, so a new package's
    dependencies can be added but never bump one that is already here. A dependency that needs a
    newer one fails, and says so."""
    constraints = tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8")
    try:
        constraints.write("\n".join(f"{n}=={v}" for n, v in before.items()) + "\n")
        constraints.close()
        return run(constraints.name)
    finally:
        os.unlink(constraints.name)


def _below_floor(name, spec) -> bool:
    """True when `name` is installed but older than the ">=X" in `spec`."""
    have = _installed_version(name)
    m = re.match(r"^>=\s*([0-9][0-9.]*)", spec or "")
    if have is None or not m:
        return False
    key = lambda v: tuple(int(x) for x in re.findall(r"\d+", v))
    return key(have) < key(m.group(1))


def install_lines(lines, timeout: int = 900, upgrade=(), on_line=None) -> dict:
    """Install the absent ones of these requirement lines, with the same guard as install_requirements:
    nothing already present moves. Never raises. A name in `upgrade` that is installed below the line's
    ">=" floor is moved up to it (and only that package: every other one stays pinned). `on_line(text)` is told each line pip prints."""
    todo = [l for l in lines if (p := parse_requirement(l)) and (_installed_version(p[0]) is None or (p[0] in upgrade and _below_floor(*p)) or above_cap(*p))]
    if not todo:
        return {"ran": False, "ok": True, "changed": [], "detail": "Nothing to install."}
    before = _pip_freeze()
    if not before:
        return {"ran": False, "ok": False, "detail": "Could not read the installed packages, so nothing was installed."}
    status = {"install": todo, "missing": [parse_requirement(l)[0] for l in todo]}
    moving = {parse_requirement(l)[0].lower().replace("_", "-") for l in todo}
    held = {n: v for n, v in before.items() if n.lower().replace("_", "-") not in moving}      # the package being moved up is the one pin lifted
    return _constrained(held, lambda path: _install_each(status, path, before, "", timeout, False, *([on_line] if on_line else [])))


def raw_progress() -> list:
    """pip's option that prints byte counts a program can read, or nothing for a pip too old to know it (before 24.1)."""
    have = [int(x) for x in re.findall(r"\d+", _installed_version("pip") or "")[:2]]
    return ["--progress-bar", "raw"] if have >= [24, 1] else []


def pip_reason(output: str) -> str:
    """The one line of pip's output that says why it failed."""
    lines = [l.strip() for l in str(output or "").splitlines() if l.strip()]
    if re.search(r"NewConnectionError|NameResolutionError|ConnectTimeoutError|Failed to establish a new connection|Network is unreachable", str(output or "")):
        return "the package site could not be reached. Check the internet connection of the machine the backend runs on, then try again"
    said = [l for l in lines if re.search(r"\berror\b", l, re.I)] or [l for l in lines if not l.startswith("[notice]")]
    return re.sub(r"^ERROR:\s*", "", said[-1])[:300] if said else "pip gave no reason"


def _pip_run(cmd, timeout, on_line):
    """subprocess.run(capture_output) that also hands every output line to `on_line` as it comes."""
    if on_line is None:
        return subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True, timeout=timeout)
    import threading
    proc = subprocess.Popen(cmd, cwd=REPO_ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    lines = []

    def read():
        for raw in proc.stdout:
            text = raw.strip()
            if not text.startswith("Progress "):               # byte counts are not part of the report kept for a failure
                lines.append(raw)
            if text:
                try:
                    on_line(text)
                except Exception:  # noqa: BLE001 -- a listener must not stop the install
                    pass
    reader = threading.Thread(target=read, daemon=True)
    reader.start()
    try:
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        proc.kill()
        reader.join(5)
        raise
    reader.join(5)
    return subprocess.CompletedProcess(cmd, proc.returncode, "".join(lines), "")


def _torch_index(installed) -> list:
    """pip's options that let it find the torchvision made for the installed torch. PyPI only has the one for its own CUDA version, and
    that one does not load beside another build of torch."""
    _, _, build = str(installed.get("torch") or "").partition("+")
    return ["--extra-index-url", f"https://download.pytorch.org/whl/{build}"] if re.fullmatch(r"cpu|cu\d+|rocm[\d.]+", build) and "torchvision" not in installed else []


def _install_each(status, constraints_path, before, floor_note, timeout, model_broken, on_line=None):
    failed, done, why = [], [], []
    for line in status.get("install", []):
        cmd = [sys.executable, "-m", "pip", "install", "--disable-pip-version-check", "-c", constraints_path, *_torch_index(before), line]
        if on_line is not None:
            cmd[5:5] = raw_progress()                 # byte counts on a pipe: the page shows the file and its speed
        try:
            proc = _pip_run(cmd, timeout, on_line)
        except subprocess.TimeoutExpired:
            failed.append((line, f"pip did not finish within {timeout}s"))
            why.append(failed[-1][1])
            continue
        except OSError as e:
            failed.append((line, f"could not run pip: {e}"))
            why.append(failed[-1][1])
            continue
        if proc.returncode != 0:
            failed.append((line, ((proc.stderr or proc.stdout or "").strip() or "pip failed")[-400:]))
            why.append(pip_reason(proc.stderr or proc.stdout))
        else:
            done.append(line)
    if model_broken:
        cmd = [sys.executable, "-m", "spacy", "download", "en_core_web_sm"]     # the model is data, not a dependency: no constraints
        try:
            proc = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True, timeout=timeout)
            if proc.returncode != 0 or not _spacy_model_loads():
                failed.append(("en_core_web_sm (spacy download)",
                               ((proc.stderr or proc.stdout or "").strip() or "the model still does not load")[-400:]))
            else:
                done.append("en_core_web_sm (spacy download)")
        except (subprocess.TimeoutExpired, OSError) as e:
            failed.append(("en_core_web_sm (spacy download)", str(e)))
    changed = _pip_diff(before, _pip_freeze())
    if changed:
        print("[FunUI update] pip changed these packages: " + ", ".join(changed))
    if failed:
        return {"ran": True, "ok": False, "changed": changed, "reason": "; ".join(dict.fromkeys(why)),
                "detail": ("Could not install: " + ", ".join(line for line, _ in failed) + ".\n"
                           + "\n".join(f"{line}:\n{tail}" for line, tail in failed)
                           + "\n\nTo do it yourself:\n"
                           + "\n".join(f"  {sys.executable} -m pip install {line}" for line, _ in failed))}
    return {"ran": True, "ok": True, "changed": changed,
            "detail": (f"Installed missing: {', '.join(status['missing'])}\n"
                       + (("Changed: " + ", ".join(changed) + "\n") if changed else "")
                       + (f"\n{floor_note}\n" if floor_note else ""))}


def _pip_freeze() -> dict:
    """{name: version} for the environment FunUI is running in. {} if pip cannot be read  - 
    an unreadable freeze must never block the install it was only meant to describe."""
    try:
        out = subprocess.run([sys.executable, "-m", "pip", "list", "--format=freeze",       # `pip freeze` names a package installed from a downloaded file by that file, without its version
                              "--exclude-editable", "--disable-pip-version-check"],
                             capture_output=True, text=True, timeout=120)
        if out.returncode != 0:
            return {}
        found = {}
        for line in (out.stdout or "").splitlines():
            if "==" in line:
                name, _, ver = line.partition("==")
                found[name.strip().lower()] = ver.strip()
        return found
    except Exception:  # noqa: BLE001
        return {}


def _pip_diff(before: dict, after: dict) -> list[str]:
    """Human-readable list of what moved. Empty when nothing did, or when either side is
    unknown - reporting every package as "new" because the freeze failed would be worse
    than saying nothing."""
    if not before or not after:
        return []
    out = []
    for name, ver in sorted(after.items()):
        was = before.get(name)
        if was is None:
            out.append(f"{name} {ver} (new)")
        elif was != ver:
            out.append(f"{name} {was} -> {ver}")
    for name in sorted(set(before) - set(after)):
        out.append(f"{name} {before[name]} (removed)")
    return out


def pull(branch: str | None = None, *, install_deps: bool = False) -> dict:
    """Fast-forward pull from origin on the given branch (current if omitted).

    `install_deps` is OFF by default and turned on by the update route. Running pip is a
    side effect no caller should acquire by accident just for asking git to move a branch  - 
    it has to be asked for at the point that means "the user pressed Update".
    """
    branch = (branch or _current_branch()).strip()
    if not branch:
        raise GitUpdateError("Could not determine current branch.")
    if branch == "HEAD":
        raise GitUpdateError("This checkout is not on a branch (it is on a single commit). Switch to a branch first.")
    if branch != _current_branch() and branch not in _list_branches():
        raise GitUpdateError(f'Branch "{branch}" is not available locally or on origin.')
    if _is_dirty(untracked=False):
        raise GitUpdateError("Working tree has local changes. Commit or stash them before updating.")
    before = _current_commit()
    fetch = _run_git("fetch", "--prune", "origin")
    if fetch.returncode != 0:
        raise GitUpdateError((fetch.stderr or fetch.stdout or "git fetch failed").strip())
    if branch != _current_branch():
        _ignored_clash(branch)
        co = _move(_ref_of(branch), "checkout", branch)
        if co.returncode != 0:
            raise GitUpdateError((co.stderr or co.stdout or "git checkout failed").strip())
    if not _on_origin(branch):                       # a branch that exists only here has nothing to pull, and nothing to lose
        return {"branch": branch, "before": before, "after": _current_commit(), "updated": False, "requirements": None, "realigned": False, "on_origin": False,
                "output": f"origin has no {branch} branch, so there is nothing to pull."}
    _ignored_clash(f"origin/{branch}")
    pull_proc = _move(f"origin/{branch}", "merge", "--ff-only", f"origin/{branch}")          # already fetched above: a line that drops now changes nothing
    realigned = False
    if pull_proc.returncode != 0:
        msg = (pull_proc.stderr or pull_proc.stdout or "git pull failed").strip()
        if _run_git("merge-base", "--is-ancestor", "HEAD", f"origin/{branch}").returncode == 0:       # nothing stands in the way of it: it could not be written
            raise GitUpdateError(f"The update could not be written, so nothing was changed.\n\n{msg}")
        # A fast-forward is impossible once upstream history has been rewritten: every
        # local commit is a different hash, so git reports the branches as diverged even
        # though the content matches. Only realign when nothing would actually be lost  - 
        # a clean tree (checked above) and no local commit whose content is missing
        # upstream. Anything else keeps the original error and the user's work.
        unique = _unique_local_commits(branch)
        if unique:
            raise GitUpdateError(
                f"{msg}\n\nThis checkout has {len(unique)} local commit(s) that are not on "
                f"origin/{branch}. Push or move them first - updating would discard them.")
        mine = _run_git("ls-files", "--others")           # an untracked file of the person's that upstream also has would be overwritten
        theirs = _run_git("ls-tree", "-r", "--name-only", f"origin/{branch}")
        if mine.returncode != 0 or theirs.returncode != 0:
            clash = ["<unknown>"]
        else:
            clash = sorted((set((mine.stdout or "").split("\n")) & set((theirs.stdout or "").split("\n"))) - {""})
        if clash:
            raise GitUpdateError(f"{msg}\n\nUpdating would overwrite your own file(s) {', '.join(clash[:5])}. Move them first.")
        reset = _move(f"origin/{branch}", "reset", "--hard", f"origin/{branch}")
        if reset.returncode != 0:
            raise GitUpdateError(msg)
        realigned = True
    after = _current_commit()
    # Dependencies are part of the update. Done BEFORE the response, so the restart the
    # caller schedules cannot race an install that is still running.
    deps = None
    if install_deps:
        deps = install_requirements()       # a no-op unless something is missing; a branch switch's own requirements are not in this pull's diff
    return {
        "branch": branch,
        "before": before,
        "after": after,
        "updated": before != after,
        "requirements": deps,
        # Surfaced so the update reads as what it was, not a silent jump to another commit.
        "realigned": realigned,
        "output": ((pull_proc.stdout or "").strip() if not realigned
                   else f"Upstream history was rewritten - realigned to origin/{branch}. "
                        "No local commits were lost."),
    }


def checkout(branch: str, *, pull_after: bool = True, install_deps: bool = False) -> dict:
    """Switch branch, optionally pull, return combined result.

    A dirty tree is auto-stashed rather than refused -- see _stash_if_dirty and
    rollback()'s reasoning, which applies the same way here: whatever was left
    uncommitted on the branch being LEFT is not why anyone pressed "switch",
    and it comes back with `git stash pop` on whichever branch they return to.
    Stashing happens before the checkout below, so pull()'s own dirty check
    (still in force, unchanged) finds a clean tree and never raises FOR THAT
    reason -- but pull() can still fail for others (diverged branches, a
    failed fetch), same as the checkout step itself can, so both run inside
    _disclosing() rather than only the checkout call being covered.
    """
    branch = (branch or "").strip()
    if not branch:
        raise GitUpdateError("Branch name is required.")
    branches = _list_branches()
    if branch not in branches:
        raise GitUpdateError(f'Branch "{branch}" is not available locally or on origin.')
    if branch != _current_branch():
        _ignored_clash(branch)                              # refused before anything is stashed or moved
    stashed = _stash_if_dirty(f"switching to {branch}", _ref_of(branch))

    def _do():
        before_branch = _current_branch()
        before_commit = _current_commit()
        if branch != before_branch:
            _ignored_clash(branch)
            co = _move(_ref_of(branch), "checkout", branch)
            if co.returncode != 0:
                raise GitUpdateError((co.stderr or co.stdout or "git checkout failed").strip())
        result = {"branch": branch, "before_branch": before_branch, "before": before_commit}
        if pull_after and _on_origin(branch):
            # Runs inside the same wrapper: pull() can fail for its own reasons
            # (diverged branches, a failed fetch) after the checkout above
            # succeeded, and that failure must still name the stash.
            try:
                pulled = pull(branch, install_deps=install_deps)
            except GitUpdateError as exc:
                if branch != before_branch:
                    raise GitUpdateError(f"Switched to {branch}, but taking its latest commits failed: {exc}\n\nThe running program still has the old code: restart it to use {branch}.") from exc
                raise
            result.update(pulled)
            result["before"] = before_commit                       # the move is from where the switch began, not from after the checkout
            result["updated"] = bool(pulled.get("updated")) or before_commit != result.get("after")
        else:
            result["after"] = _current_commit()
            result["updated"] = result["before"] != result["after"]
            if install_deps:
                result["requirements"] = install_requirements()       # whatever the branch needs and this environment lacks
        return result

    result = _disclosing(stashed, _do)
    if stashed:
        result["stashed"] = stashed
    return result
