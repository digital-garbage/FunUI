"""The closed vocabularies of the v6 contracts.

Closed on purpose: a name outside these sets has no meaning anywhere, so a
declaration that uses one is refused instead of being half understood.
"""

# Bumped when the shape of a declaration changes. An older declaration is refused,
# never adapted: guessing what an old declaration meant is how behaviour changes
# without anyone noticing.
CONTRACT_VERSION = 2

# Where a module's code runs. A client-side module shapes what the person sees and
# never joins a job; a server-side one joins jobs; "both" does each.
SIDES = ("client", "server", "both")

# The spine of every job, in order. Core owns it and every station has a baseline
# that runs the floor (a prompt and an empty latent), so no module is needed for a
# valid run and none can take a run below it.
STATIONS = ("load", "prepare", "sample", "decode", "post", "save")

# Named values a job carries from station to station. A module may also declare a
# namespaced value of its own ("<module id>.<name>"), which only it and the modules
# naming it see.
VALUES = frozenset({
    "components", "text", "cond", "negative_cond", "latent", "noise", "sigmas",
    "samples", "video", "audio", "picture", "references",
})

# What the baselines write, and at which station. A model's own declaration may
# take away outputs it does not make (a picture model writes no video or audio).
BASELINE_WRITES = {
    "load": ("components",),
    "prepare": ("text", "cond", "negative_cond", "latent", "noise"),
    "sample": ("sigmas", "samples"),
    "decode": ("video", "audio", "picture"),
    "post": (),
    "save": (),
}

# Points in a run where a module can attach. Each one chains: a hook is written as
# if it were alone and calls the rest of the chain. Hooks belong to the run and are
# gone when it ends, however it ends.
HOOK_POINTS = frozenset({
    "run", "loop", "prepare", "schedule", "step_before", "step_after", "model_call",
    "guidance_pre", "guidance_post", "guidance", "block", "attention", "denoise_mask",
})

# Kinds of provider the server can offer; the manifest names which one a job uses.
PROVIDER_KINDS = ("attention", "engine", "precision")

STATUSES = ("proven", "experimental")
