"""Block map: where in the model, and how hard, a per-block feature should act.

Ported from v5. A profile run (switched on from Settings > Refinement & Taste, off by default) nudges one group of blocks at a time and
measures how far the picture guess moves and how much of that move is fine-detail noise (see measure.py). It costs extra model calls
on three steps of one run, then writes a map for this model on this server. Features that act on chosen blocks read the map from the
run state and scale their strength block by block, around 1 on average, so a strength setting keeps its meaning. With no map, or a
flat one, every multiplier is 1 and nothing changes.
"""

CONTRACT = 2
ID = "block_map"
TITLE = "Block map"
SIDE = "server"
STATION = "sample"
MOUNT = "generation.sampling"
CATEGORY = "sampling"
FAMILY = "Block"
STATUS = "experimental"
REQUIRES = ["video_stream"]
HOOKS = ["model_call", "block", "attention", "step_after"]

SETTINGS = {
    "follow": {"type": "bool", "default": True, "label": "Follow the block map",
               "hint": "Spreads each per-block feature's strength by how much each block can take. Does nothing until a profile of this model has been made."},
}
