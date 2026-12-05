"""Camera conditioning for the SparkStreamer adapter (projective rotary encoding, "PRoPE").

The last 32 of each head's 128 dimensions carry the camera: they are read as 8 vectors of 4 numbers, and each token's 4x4 projection matrix P
(intrinsics times world-to-camera pose) acts on them, so that attention scores depend on the two cameras' relative projection:
    q' = P^T q     k' = P^-1 k     v' = P^-1 v     out = P out'
Poses are taken relative to the clip's first frame and the translation is squeezed by log1p(r) / (4 r) ("logd4"). The focal lengths are the
fixed ones the authors use, whatever a picture's own are. Rows that are not picture (text, sound, references) have the identity camera,
and with every camera the identity the attention is unchanged. Read from the authors' released code and not checked against the weights.
"""

import math

import torch

DIMS = 32                                   # the part of a head carrying the camera
FIXED_FX, FIXED_FY = 50.0 / 99.0, 0.898     # normalised focal lengths, as in the authors' code (fy given as "about 0.898")
LATENT_FRAME_AT = (0, 4, 8, 12, 16)         # the pixel frame inside a 17-frame block each of its 5 latent frames stands at
BLOCK_FRAMES = 17
PRESETS = ("static", "pan", "dolly", "orbit")


def latent_pixel_frame(k, chunk=5):
    """The pixel frame latent frame `k` of a clip stands at, when it is made in chunks of `chunk` latent frames (a chunk is 17 frames a block of 5)."""
    j = k % chunk
    return (4 * chunk - 3 * -(-chunk // 5)) * (k // chunk) + 17 * (j // 5) + 4 * (j % 5)


def intrinsics():
    return torch.tensor([[FIXED_FX, 0.0, 0.5], [0.0, FIXED_FY, 0.5], [0.0, 0.0, 1.0]], dtype=torch.float32)


def projections(c2w):
    """c2w [F, 4, 4] camera-to-world poses -> P [F, 4, 4]: intrinsics times the world-to-camera pose relative to the first frame."""
    c2w = c2w.float()
    rel = torch.linalg.inv(c2w[:1]) @ c2w
    w2c = torch.linalg.inv(rel)
    t = w2c[:, :3, 3]
    r = t.norm(dim=-1, keepdim=True)
    squeeze = torch.where(r > 1e-8, torch.log1p(r) / (4.0 * r.clamp(min=1e-8)), torch.ones_like(r))
    w2c = w2c.clone()
    w2c[:, :3, 3] = t * squeeze
    k4 = torch.eye(4)
    k4[:3, :3] = intrinsics()
    return k4 @ w2c


def preset_poses(kind, amount, frames, fps=24.0):
    """c2w [frames, 4, 4] for a simple move. pan: `amount` x 20 degrees a second about the vertical axis; dolly: `amount` units a second
    along the view; orbit: `amount` x 20 degrees a second around a point 3 units ahead. static: no move."""
    if kind not in PRESETS:
        raise ValueError(f"A camera move is one of {', '.join(PRESETS)}.")
    out = torch.eye(4).repeat(frames, 1, 1)
    if kind == "static" or amount == 0:
        return out
    sec = torch.arange(frames, dtype=torch.float32) / fps
    if kind == "dolly":
        out[:, 2, 3] = amount * sec
        return out
    theta = torch.deg2rad(torch.tensor(20.0 * amount)) * sec
    c, s = torch.cos(theta), torch.sin(theta)
    out[:, 0, 0], out[:, 0, 2], out[:, 2, 0], out[:, 2, 2] = c, s, -s, c            # a turn about the vertical axis
    if kind == "orbit":
        d = 3.0
        out[:, 0, 3], out[:, 2, 3] = -d * s, d - d * c
    return out


def identity_rows(rows):
    return torch.eye(4).repeat(rows, 1, 1)


class Camera:
    """The per-row projections of one call, and the transform of q, k, v and the output."""

    def __init__(self, poses):
        self.poses = poses                  # c2w for pixel frames 0.. of the whole clip (long enough for every chunk)
        self.chunk = 5                      # latent frames in a streamed chunk
        self.origin = 0                     # the pixel frame the video rows of the call start at (a streamed chunk's place in the clip)
        self.cache = {}

    def rows(self, layout, device, dtype):
        """P for every row of the call [S, 4, 4]: the picture rows by their latent frame, finished chunks by theirs, the rest identity."""
        key = (id(layout), self.origin, device, dtype)
        got = self.cache.get(key)
        if got is None:
            self.cache.clear()
            frames = max(1, int(layout.signature[1]))
            lo = max(self.origin, 0)
            need = lo + (4 * self.chunk - 3 * -(-self.chunk // 5)) * (frames // self.chunk + 2)
            P_all = projections(self._poses(need + 400))
            rows = identity_rows(layout.seq_len)
            va, vb, _ = next(s for s in layout.segments if s[2] == "video")
            per_frame = (vb - va) // frames
            for k in range(frames):
                rows[va + k * per_frame:va + (k + 1) * per_frame] = P_all[lo + latent_pixel_frame(k, self.chunk)]
            for a, b, idx, vt in getattr(layout, "cond_frames", ()):
                step = (b - a) // max(vt, 1)
                for k in range(vt):
                    f = min(max(lo + idx + latent_pixel_frame(k, self.chunk), 0), P_all.shape[0] - 1)
                    rows[a + k * step:a + (k + 1) * step] = P_all[f]
            got = rows.to(device=device, dtype=torch.float32)
            self.cache[key] = got
        return got

    def _poses(self, n):
        if self.poses.shape[0] >= n:
            return self.poses
        pad = self.poses[-1:].repeat(n - self.poses.shape[0], 1, 1)
        return torch.cat([self.poses, pad])

    def encode(self, q, k, v, layout):
        """q, k, v [1, H, S, D] -> the same with the camera dimensions transformed, and the matrices to decode the output with."""
        P = self.rows(layout, q.device, q.dtype)
        inv = torch.linalg.inv(P)
        return (_apply(q, P.transpose(-1, -2)), _apply(k, inv), _apply(v, inv)), P

    def decode(self, out, P):
        return _apply(out, P)


def _apply(x, M):
    """The last DIMS dimensions of x [1, H, S, D], as 4-vectors, multiplied by each row's 4x4 matrix M [S, 4, 4]."""
    head, cam = x[..., :-DIMS], x[..., -DIMS:]
    cam = cam.reshape(*cam.shape[:-1], DIMS // 4, 4).float()
    cam = torch.einsum("sij,bhsdj->bhsdi", M.float(), cam).reshape(*x.shape[:-1], DIMS)
    return torch.cat([head, cam.to(x.dtype)], dim=-1)
