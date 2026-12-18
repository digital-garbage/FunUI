"""Full control: the backend stops protecting you, and says so.

Ported from v5. Values that cannot work are normally refused before a run starts (a step count out of range, a size that is
not a multiple of 32). With this on, most of those refusals step aside and the real
behaviour, or the real error, shows. One switch, off by default; a run made with it says so in its log.
"""

CONTRACT = 2
ID = "full_control"
TITLE = "Full control"
SIDE = "server"
STATION = "load"
MOUNT = "settings.general"
CATEGORY = "system"
STATUS = "proven"
SWITCH = "enabled"

SETTINGS = {
    "enabled": {"type": "bool", "default": False, "label": "Full control",
                "hint": "Stop refusing settings that look wrong, and let failures surface. A size the model cannot take is still refused. If something breaks because of a setting, that is yours to fix."},
}
