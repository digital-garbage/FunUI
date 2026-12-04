"""The history cache of a streamed run: the keys and values of the finished chunks, kept per attention block.

After a chunk is done, one "commit" forward lays the chunks the next one will see (the same condition blocks, at the same places) and
stores the keys and values of their rows. The next chunk's steps then leave those rows out of the model and attend to the stored ones
as well, so only the new chunk's own rows are processed. The finished chunks do not see the chunk being made (they were read once,
before it existed); that is the one thing this changes against sending them as condition rows every step.
"""

import torch


class HistoryCache:
    def __init__(self):
        self.blocks = {}                 # block index -> (keys, values), each [1, H, rows, D], already placed for the next chunk
        self.capturing = False           # a commit forward is running: store what the history rows produce
        self.live = False                # steps are running with the stored rows (the history is not in the layout)
        self.rows = 0

    def clear(self):
        self.blocks.clear()
        self.capturing = self.live = False
        self.rows = 0

    @staticmethod
    def history_rows(layout):
        """The rows of the condition blocks (picture and sound) in a layout, as a LongTensor."""
        parts = [torch.arange(a, b) for a, b, kind in layout.segments if kind in ("cond", "cond_audio")]
        return torch.cat(parts) if parts else torch.zeros(0, dtype=torch.long)

    def capture(self, info, k, v):
        layout = info.get("layout")
        if layout is None or info.get("block_index") is None:
            return
        rows = self.history_rows(layout).to(k.device)
        if rows.numel():
            self.blocks[info["block_index"]] = (k[:, :, rows].detach().clone(), v[:, :, rows].detach().clone())
            self.rows = int(rows.numel())

    def extra(self, info, like):
        """The stored keys and values for this block, on the query's device and dtype; None when there are none."""
        got = self.blocks.get(info.get("block_index")) if self.live else None
        if got is None:
            return None
        return got[0].to(device=like.device, dtype=like.dtype), got[1].to(device=like.device, dtype=like.dtype)

    def bytes(self):
        return sum(k.numel() * k.element_size() + v.numel() * v.element_size() for k, v in self.blocks.values())
