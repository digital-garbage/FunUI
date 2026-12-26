"""build(): anchor + scene text + postfix, with $variables and shortcuts
expanded across the whole combined string, so that a shortcut trigger spanning
the anchor/scene boundary, or standing inside a variable, still matches.
"""

from core import prompt_build, shortcuts


def _sc(triggers, replacements):
    return shortcuts.Shortcut(name=triggers[0], triggers=triggers, replacements=replacements)


def test_anchor_and_postfix_wrap_the_scene_text():
    out = prompt_build.build("a fox runs", anchor="cinematic", postfix="4k")
    assert out == "cinematic a fox runs 4k"


def test_postfix_is_dropped_when_disabled():
    out = prompt_build.build("a fox runs", anchor="cinematic", postfix="4k", postfix_enabled=False)
    assert out == "cinematic a fox runs"


def test_empty_anchor_and_postfix_leave_only_the_scene_text():
    assert prompt_build.build("a fox runs") == "a fox runs"


def test_a_shortcut_expands_inside_the_combined_string():
    out = prompt_build.build("a fox runs", anchor="", postfix="",
                              shortcuts=[_sc(["fox"], ["red fox"])])
    assert out == "a red fox runs"


def test_a_shortcut_can_span_the_anchor_and_scene_boundary():
    out = prompt_build.build("hour scene", anchor="golden",
                              shortcuts=[_sc(["golden hour"], ["warm light"])])
    assert out == "warm light scene"


def test_variables_resolve_after_shortcuts_expand():
    out = prompt_build.build("a $animal runs", shortcuts=[_sc(["runs"], ["runs fast"])],
                              variables=[{"name": "animal", "value": "fox"}])
    assert out == "a fox runs fast"


def _two(text, items, variables, **kw):
    return prompt_build.build(text, shortcuts=[_sc(*i) for i in items], variables=[{"name": n, "value": v} for n, v in variables.items()], **kw)


def test_a_shortcut_inside_a_variable_expands():
    fox = (["fox"], ["red fox"])
    assert _two("$style", [fox], {"style": "a fox runs"}) == "a red fox runs"
    assert _two("$a", [fox], {"a": "see $b", "b": "the fox"}) == "see the red fox", "through another variable"
    assert _two("hi", [fox], {"a": "a fox"}, anchor="$a", postfix="$a!") == "a red fox hi a red fox!", "in the prefix and the postfix"
    assert _two("golden $when", [(["golden hour"], ["warm light"])], {"when": "hour"}) == "warm light", "a trigger half typed, half variable"
    assert _two("$fox", [fox], {"fox": "a cat"}) == "a cat", "a variable named like a trigger is still the variable"


def test_a_variable_inside_a_shortcut_is_filled_in_and_its_shortcuts_expand():
    items = [(["MEET"], ["she meets $hero"]), (["tall"], ["very tall"])]
    assert _two("MEET now", items, {"hero": "a tall man"}) == "she meets a very tall man now"
    assert _two("MEET now", items, {}) == "she meets $hero now"


def test_shortcuts_and_variables_that_name_each_other_end():
    assert _two("a fox", [(["fox"], ["$animal"])], {"animal": "red fox"}) == "a red fox"
    assert _two("one", [(["one"], ["$a"]), (["two"], ["$b"])], {"a": "two", "b": "one"}) == "one"
    many = [([f"t{i}"], [f"$v{i} $v{i}"]) for i in range(60)]
    import time
    began = time.monotonic()
    _two("t0", many, {f"v{i}": f"t{i + 1}" for i in range(60)})
    assert time.monotonic() - began < 10


def test_choices_and_picks_inside_a_variable_follow_the_same_rules():
    items = [(["dance"], ["she dances"]), (["zoom"], ["it zooms"])]
    assert _two("$v", items, {"v": "dance|zoom"}) == "⟦she dances¦it zooms⟧"
    wild = [(["colour"], ["red", "green", "blue", "white"])]
    typed = [_two("a colour car", wild, {}, seed=s) for s in range(1, 20)]
    assert [_two("$v car", wild, {"v": "a colour"}, seed=s) for s in range(1, 20)] == typed and len(set(typed)) > 1


def test_the_prefix_and_postfix_are_still_told_apart_with_shortcuts_in_variables():
    kw = dict(anchor="$a", postfix="$a", shortcuts=[_sc(["fox"], ["red fox"])], variables=[{"name": "a", "value": "a fox"}], seed=1)
    assert prompt_build.build_parts("hello", **kw) == {"head": "a red fox", "tail": "a red fox"}


def test_whitespace_only_scene_text_with_no_anchor_or_postfix_is_empty():
    assert prompt_build.build("   ") == ""


def test_a_lone_sh_becomes_the_next_shot_only_when_switched_on():
    from core.prompt_build import build, number_shots
    assert build("MPOV sh WALKIN sh GREET sh DRINK", shot_numbers=True) == "MPOV [Shot 1] WALKIN [Shot 2] GREET [Shot 3] DRINK"
    assert build("MPOV sh WALKIN", shot_numbers=False) == "MPOV sh WALKIN"
    assert number_shots("[Shot 1] intro sh more") == "[Shot 1] intro [Shot 2] more"
    assert number_shots("she shh run.sh sh, sh") == "she shh run.sh [Shot 1], [Shot 2]"


def test_shot_numbers_go_on_from_a_tag_already_in_the_prefix():
    from core.prompt_build import build, number_shots

    for tag in ("[Shot 1]", "[shot 1]", "[ Shot 1 ]", "[Shot1]", "[Shot 1: wide]", "(Shot 1)", "[Shot 1]:", "[SHOT 1]", "Shot 1:"):
        out = build("walks sh runs sh ends", anchor="$pre", variables=[{"name": "pre", "value": f"A video. {tag}"}], shot_numbers=True)
        assert out == f"A video. {tag} walks [Shot 2] runs [Shot 3] ends"
    assert number_shots("[Shot 3] a sh b") == "[Shot 3] a [Shot 4] b"
    assert number_shots("intro [Shot 1] sh a sh b") == "intro [Shot 1] a [Shot 2] b", "sh straight after a tag is that shot"
    assert number_shots("⟦[Shot 1] a¦[Shot 1] b⟧ sh c") == "⟦[Shot 1] a¦[Shot 1] b⟧ [Shot 2] c"
    assert number_shots("(a long shot 2 of it) sh c") == "(a long shot 2 of it) [Shot 1] c"
