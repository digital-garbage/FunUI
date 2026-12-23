"""Keep recently established appearances through brief, abrupt reversals in H3 video."""

CONTRACT = 2
ID = "state_persistence"
TITLE = "State persistence"
SIDE = "server"
STATION = "sample"
MOUNT = "generation.sampling"
CATEGORY = "sampling"
STATUS = "experimental"
REQUIRES = ["video_stream", "audio_stream", "flow_shift"]
HOOKS = ["step_before", "step_after"]
BEFORE = ["streaming", "sla"]
SWITCH = "enabled"

SETTINGS = {
    "enabled": {"type": "bool", "default": False, "label": TITLE,
                "hint": "Helps a change last, for example when a jacket suddenly reappears after coming off. "
                        "Can resist an intentional quick reversal. Streaming remembers changes across chunks while the same area can be tracked. Experimental."},
}
