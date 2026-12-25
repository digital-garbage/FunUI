"""Block influence: which blocks move the picture, and does it differ on clips you liked?

MEASUREMENT ONLY: nothing about a generation changes. Each block of a residual transformer adds `x_next = x + f(x)`. On every step this
records how big f(x) is on the PICTURE rows (raw, and relative to x), and whether each block's push goes the same way as the block before it.
A run's averages wait on the Taste key for a rating, like every other learner; the profile of rated runs is read on this computer.

What it can and cannot say: a big push means the block moved the stream there, not that the move reached the finished clip (later blocks can
undo an early one). If every block moves the stream equally (flat), rating-driven per-block weighting has nothing to aim at: a flat result
is a real answer here, not a failure.

Switched on from Settings > Refinement & Taste (off by default; it is optional research data). The switch lives on this computer and is
sent with each run, so a toggle reaches the next generation.
"""

CONTRACT = 2
ID = "block_influence"
TITLE = "Block influence"
SIDE = "both"
STATION = "sample"
MOUNT = "generation.sampling"
CATEGORY = "system"
FAMILY = "Block"
STATUS = "experimental"
REQUIRES = ["video_stream"]
HOOKS = ["block", "step_after"]
BEFORE = ["block_map"]
SETTINGS = {}
