"""Sparse local motion in the target video's attention values, before steering."""
import torch

BLOCKS = (10, 25, 40, 43, 45, 48)


def sites(layout, device, prefix=0):
    signature = getattr(layout, "signature", None)
    if not signature or len(signature) != 5:
        return None
    _, frames, h, w, _ = signature
    span = next(((a, b) for a, b, kind in layout.segments if kind == "video"), None)
    return places(span, frames, h // 2, w // 2, device, prefix)  # H3 packs each 2x2 latent patch into one video row


def places(span, frames, h, w, device, prefix=0):
    """Where to look in the video's rows `span`, which are `frames` of h by w."""
    if not span or frames - prefix < 2 or min(h, w) < 3 or span[1] - span[0] != frames*h*w:
        return None
    # Four adjacent-frame pairs, 6x6 interior points and their 3x3 search windows.
    def axis(last, n):
        return torch.linspace(0, last, n, device=device).round().long()
    t, y, x = torch.meshgrid(axis(frames-prefix-2, 4)+prefix, axis(h-3, 6)+1, axis(w-3, 6)+1, indexing="ij")
    center = span[0] + (t*h+y)*w+x
    offsets = torch.cartesian_prod(torch.arange(-1, 2, device=device), torch.arange(-1, 2, device=device))
    window = center[..., None] + h*w + offsets[:, 0]*w + offsets[:, 1]
    return torch.cat((center[..., None], window), -1), offsets, span[1]


@torch.no_grad()
def measure(v, grid):
    if grid is None or v.ndim != 4 or v.size(2) < grid[2]:
        return None
    indices, offsets, _ = grid
    # Two heads only. Gather before widening and never copy a whole sequence.
    features = v[0, ::(v.size(1)+1)//2, indices, :].movedim(0, -2).flatten(-2).float()
    features = features - features.mean((1, 2, 3), keepdim=True)
    features = torch.nn.functional.normalize(features, dim=-1)
    match = (features[..., :1, :] * features[..., 1:, :]).sum(-1)
    best, which = match.topk(2, dim=-1)
    confidence = ((best[..., 0]-best[..., 1])*4).clamp(0, 1) * best[..., 0].clamp(0, 1)
    flow = offsets[which[..., 0]].float() * confidence[..., None]
    # Median translation approximates a pan only when the background dominates.
    pan = flow.flatten(1, 2).median(1).values
    local = flow - pan[:, None, None]
    return torch.cat((pan, local.flatten(1), confidence.flatten(1)), 1).half()
