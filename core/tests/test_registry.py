"""Scanning a real tree of modules, most of them deliberately broken.

The fixtures under fixtures/fixture_modules are the point: one good module and
five ways of being wrong, so "a broken module is absent, not fatal" is a thing
the suite demonstrates rather than a claim in a comment.
"""

from pathlib import Path

import pytest

from core import registry as registry_mod

FIXTURES = Path(__file__).parent / "fixtures" / "fixture_modules"
PACKAGE = "core.tests.fixtures.fixture_modules"


@pytest.fixture(scope="module")
def scanned():
    return registry_mod.scan(FIXTURES, package=PACKAGE)


def test_the_good_module_loads(scanned):
    assert "audio_clock" in scanned.specs
    spec = scanned.specs["audio_clock"]
    assert spec.title == "Audio clock"
    assert spec.stage == "conditioning"
    assert spec.category == "guidance"
    assert spec.status == "proven"


def test_a_module_that_raises_on_import_is_absent_not_fatal(scanned):
    # The scan completed and returned other modules, which is the guarantee.
    assert "explodes" not in scanned.specs
    assert any("raises" in where for where, _ in scanned.failed)
    assert scanned.specs, "one bad module did not take the rest down with it"


@pytest.mark.parametrize("bad_id", ["bad_ui", "bad_label", "no_default"])
def test_an_invalid_declaration_never_reaches_the_manifest(scanned, bad_id):
    assert bad_id not in scanned.specs


def test_every_failure_says_why(scanned):
    # A module that is silently missing is indistinguishable from one that was
    # never installed; the log line is what makes it debuggable.
    assert scanned.failed
    for where, why in scanned.failed:
        assert where and why, f"failure recorded with no reason: {where!r} {why!r}"


def test_defaults_are_available_without_any_ui(scanned):
    assert scanned.specs["audio_clock"].defaults() == {
        "enabled": True, "strength": 0.65, "mode": "beat",
    }


def test_a_duplicate_id_is_refused_rather_than_decided_by_import_order():
    reg = registry_mod.Registry()
    from core.schema import validate
    a = validate({"id": "x", "title": "A", "mount": "m"}, source="one")
    b = validate({"id": "x", "title": "B", "mount": "m"}, source="two")
    reg.add(a)
    reg.add(b)
    assert reg.specs["x"].title == "A"
    assert any("duplicate id" in why for _, why in reg.failed)


def test_a_scan_under_a_redirected_modules_dir_does_not_outlive_the_test(monkeypatch, tmp_path):
    """The cache is session-wide, so a test that redirects MODULES_DIR and lets
    a scan happen leaves every later test looking at its temp directory.

    monkeypatch.setattr on the cached registry is what puts it back; this asserts
    that it does, because the failure it prevents shows up in other files and
    looks like anything but a scan.
    """
    from core import config, registry as registry_mod

    real = registry_mod.current()
    assert real.specs, "this test needs a real installation to compare against"

    def redirected():
        monkeypatch.setattr(config, "MODULES_DIR", tmp_path / "nothing-here")
        monkeypatch.setattr(registry_mod, "_current", registry_mod._current, raising=False)
        registry_mod.current(rescan=True)
        return registry_mod.current().specs

    assert redirected() == {}, "the redirect did not take effect"
    monkeypatch.undo()
    assert registry_mod.current().specs, "the empty scan outlived its test"


def test_a_provider_that_raises_is_skipped_and_said_once():
    """One broken provider must not take the question down, and must not stay silent or repeat on every call."""
    from core import log
    from core.schema import validate
    log._reset()
    reg = registry_mod.Registry()
    reg.add(validate({"id": "bad", "title": "B", "mount": "m", "provides": {"cap": lambda: 1 / 0}}, source="a"))
    reg.add(validate({"id": "good", "title": "G", "mount": "m", "provides": {"cap": lambda: "ok"}}, source="b"))
    assert reg.ask("cap") == "ok" and reg.ask("cap") == "ok"
    said = [r for r in log.history() if "failed while answering" in r["message"]]
    assert len(said) == 1 and "ZeroDivisionError" in said[0]["message"]


def test_a_provider_that_fails_in_a_new_way_is_said_again():
    from core import log
    from core.schema import validate
    log._reset()
    calls = iter([ValueError("a"), MemoryError("b")])

    def flaky():
        raise next(calls)
    reg = registry_mod.Registry()
    reg.add(validate({"id": "flaky", "title": "F", "mount": "m", "provides": {"cap": flaky}}, source="a"))
    reg.ask("cap"); reg.ask("cap")
    said = [r["message"] for r in log.history() if "failed while answering" in r["message"]]
    assert len(said) == 2 and "ValueError" in said[0] and "MemoryError" in said[1]


def test_the_same_kind_of_failure_with_new_text_every_call_is_said_once():
    """The spam guard: a provider asked on every sampling step must not fill the log."""
    from core import log
    from core.schema import validate
    log._reset()
    n = iter(range(100))

    def noisy():
        raise ValueError(f"row {next(n)}")
    reg = registry_mod.Registry()
    reg.add(validate({"id": "noisy", "title": "N", "mount": "m", "provides": {"cap": noisy}}, source="a"))
    for _ in range(30):
        reg.ask("cap")
    assert len([r for r in log.history() if "failed while answering" in r["message"]]) == 1


def test_a_duplicate_id_is_said_in_the_log_not_only_in_settings():
    from core import log
    from core.schema import validate
    log._reset()
    reg = registry_mod.Registry()
    reg.add(validate({"id": "dup", "title": "A", "mount": "m"}, source="one"))
    reg.add(validate({"id": "dup", "title": "B", "mount": "m"}, source="two"))
    assert any("duplicate id" in r["message"] for r in log.history())


def test_route_providers_that_raise_are_said_by_name_once_each():
    from core import log, routes
    log._reset()
    a = type("S", (), {"id": "mod_a"})()
    b = type("S", (), {"id": "mod_b"})()
    for s in (a, b, a, b):
        routes._provider_failed("settings_sink", KeyError("x"), s)
    said = [r for r in log.history() if "failed while answering" in r["message"]]
    assert sorted(r["source"] for r in said) == ["settings_sink (mod_a)", "settings_sink (mod_b)"]
