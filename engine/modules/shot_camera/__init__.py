"""Movement infusion: cut times, views and camera moves for the [Shot N] blocks of an H3 prompt, chosen by rules.

Ported from v5. MiniMax H3 reads shots written into the prompt ("[Shot 2] At 00:03.000, the camera cuts to... The camera
pushes in toward the lamp."). This writes them for you, with no language model: a small spaCy tagger finds what each shot
is about (the camera add-on, optional), a few words pick the move. Off by default. Deterministic: the same prompt gives the
same shots; "Variation" re-rolls. `[Shot N]` is H3's own shot, never a timeline scene.
"""

CONTRACT = 2
ID = "shot_camera"
TITLE = "Movement infusion"
SIDE = "both"
STATION = "prepare"
MOUNT = "generation.prompt"
CATEGORY = "conditioning"
FAMILY = "Prompt"
STATUS = "experimental"
REQUIRES = ["shot_prompts"]
SWITCH = "enabled"

SETTINGS = {
    "enabled": {"type": "bool", "default": False, "label": "Movement infusion",
                "hint": "Writes camera moves, cut times, views and focus into your prompt before the run, so the camera moves without you describing it. Turn on the parts you want below. A plain prompt is one shot; write [Shot 1], [Shot 2] for several."},
    "camera_moves": {"type": "bool", "default": False, "label": "Camera moves",
                     "hint": "Adds a camera move, aimed at the most specific thing in the shot, to every [Shot N] that has none."},
    "camera_moves_chance": {"type": "float", "default": 0.7, "min": 0.05, "max": 1.0, "step": 0.05, "label": "Chance a shot gets a move",
                            "hint": "1 = every shot without a move gets one. Lower gives fewer; once you have rated enough shots it also follows how often you keep a move.",
                            "when": {"camera_moves": True}},
    "focus_infusion_chance": {"type": "float", "default": 0.0, "min": 0.0, "max": 1.0, "step": 0.05, "label": "Chance of focus infusion",
                              "hint": "0: never. 1: camera focus always aims at a word your prompts keep returning to. Needs camera moves on and a few prompts seen.",
                              "when": {"camera_moves": True}},
    "reframe_same_shot": {"type": "bool", "default": False, "label": "Reframe within the shot",
                          "hint": "Moves the camera to what the next action is about without a cut, as one continuous take."},
    "reframe_chance": {"type": "float", "default": 0.5, "min": 0.0, "max": 1.0, "step": 0.05, "label": "Chance of a reframe",
                       "hint": "1 = always reframe between those shortcuts, 0 = never. Ratings nudge the values in between.",
                       "when": {"reframe_same_shot": True}},
    "shot_cuts": {"type": "bool", "default": False, "label": "Shot cut times",
                  "hint": "Shots after the first open with their cut time, spread across the length of the video."},
    "cut_same_shot": {"type": "bool", "default": False, "label": "Cut within the same shot",
                      "hint": "Splits a shot where one shortcut ends and the next begins, so each part gets its own time, view and focus."},
    "shot_cuts_chance": {"type": "float", "default": 0.5, "min": 0.0, "max": 1.0, "step": 0.05, "label": "Chance of a cut within the shot",
                         "hint": "1 = always cut between those shortcuts, 0 = never. Ratings nudge the values in between.",
                         "when": {"cut_same_shot": True}},
    "cut_difference_chance": {"type": "float", "default": 0.0, "min": 0.0, "max": 1.0, "step": 0.05, "label": "Chance of an unusual transition",
                              "hint": "0 = plain cuts. 1 = every cut a dissolve, fade or wipe, mixed. Needs a cut option on.",
                              "needs_any": ["shot_cuts", "cut_same_shot"]},
    "uneven_shots_chance": {"type": "float", "default": 0.0, "min": 0.0, "max": 1.0, "step": 0.05, "label": "Chance of an uneven shot length",
                            "hint": "0: equal shot lengths. 1: busier text gets longer shots. Needs a cut option on.",
                            "needs_any": ["shot_cuts", "cut_same_shot"]},
    "shot_views": {"type": "bool", "default": False, "label": "Shot views",
                   "hint": "Shots after the first (or a prompt's only shot) that state no view open on one (side, from above, POV…), never the same as the shot before."},
    "shot_views_chance": {"type": "float", "default": 0.4, "min": 0.0, "max": 1.0, "step": 0.05, "label": "Chance a shot gets a view",
                          "hint": "1 = every shot after the first that states no view gets one, 0 = none. Ratings change which views come up, not how often.",
                          "when": {"shot_views": True}},
    "detail_notes": {"type": "bool", "default": False, "label": "Liked details",
                     "hint": "Adds a short liked detail of a body part the shot already names, as its own sentence at the end."},
    "detail_notes_chance": {"type": "float", "default": 0.5, "min": 0.0, "max": 1.0, "step": 0.05, "label": "Chance of a liked detail",
                            "hint": "1 = always add a matching detail, 0 = never. Ratings nudge the values in between. A detail that keeps coming back bad is dropped.",
                            "when": {"detail_notes": True}},
    "variation": {"type": "int", "default": 0, "min": 0, "max": 9999, "label": "Variation",
                  "hint": "The same prompt always gets the same shots. Change this number to draw different ones."},
    "project": {"type": "text", "default": "", "label": "Project", "home": "app",
                "hint": "The project this run belongs to (set by the app). Focus infusion draws on the words of this project's earlier prompts."},
}

for _key, _row in SETTINGS.items():
    if _key != "enabled":
        _row["when"] = {"enabled": True, **(_row.get("when") or {})}
