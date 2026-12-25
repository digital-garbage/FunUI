"""Moving the server's code to the client's branch and commit. Light on purpose: the control process runs it while the worker is down."""


def move_code(branch: str, commit: str = "") -> dict:
    """Checkout and pull `branch`, then take `commit` exactly when it differs and origin has it."""
    from core import update as u
    before = u._current_commit()
    u._run_git("fetch", "--prune", "origin")          # a branch made since the last fetch is known here too
    held = u._run_git("branch", "-r", "--contains", commit) if commit else None
    if commit and (held.returncode != 0 or not (held.stdout or "").strip()):
        raise u.GitUpdateError(f"The server cannot find commit {commit[:8]} on origin: push it first.")      # before anything moves
    if branch != u._current_branch():
        if u._is_dirty(untracked=False):
            raise u.GitUpdateError("The server's copy has local changes; it was left as it is.")
        result = u.checkout(branch, pull_after=True, install_deps=True)
    else:
        result = u.pull(branch, install_deps=True)
    if commit and not (u._run_git("rev-parse", "HEAD").stdout or "").strip().startswith(commit):
        if u._is_dirty(untracked=False):
            raise u.GitUpdateError("The server's copy has local changes; it stays where it is now (on the new branch).")
        if u._unique_local_commits(u._current_branch()):
            raise u.GitUpdateError("The server's copy has commits of its own that origin does not have; it stays where it is now.")
        mine = u._run_git("ls-files", "--others")                   # a file of the server's own that the target also tracks would be overwritten
        theirs = u._run_git("ls-tree", "-r", "--name-only", commit)
        if mine.returncode != 0 or theirs.returncode != 0:
            raise u.GitUpdateError("The server's own files could not be checked; it was left as it is.")
        clash = sorted((set((mine.stdout or "").split("\n")) & set((theirs.stdout or "").split("\n"))) - {""})
        if clash:
            raise u.GitUpdateError(f"Moving would overwrite the server's own file(s) {', '.join(clash[:5])}; it was left as it is.")
        u._ignored_clash(commit)
        reset = u._move(commit, "reset", "--hard", commit)
        if reset.returncode != 0:
            raise u.GitUpdateError((reset.stderr or "git reset failed").strip())
    after = u._current_commit()
    return {"branch": branch, "before": before, "after": after, "moved": before != after,
            "requirements": result.get("requirements"), **({"stashed": result["stashed"]} if result.get("stashed") else {})}
