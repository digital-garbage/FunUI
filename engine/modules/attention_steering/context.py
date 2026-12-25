"""Small observations from the normal H3 forward pass."""
import base64
import hashlib

import torch

from . import vocabulary


def condition(run, directions):
    values = getattr(run, "values", None) or {}
    x, tags = values.get("prompt"), values.get("text_tags")
    if not callable(values.get("prompt_offsets")) or tags is None or x is None:
        return 0
    placed = values["prompt_offsets"]()
    if not placed:
        return 0
    base, offsets = placed
    indices = {end: base+i for i, (_, end) in enumerate(offsets)}
    flags = tags.cpu().tolist()
    eligible = {key: indices[end] for key, end in vocabulary.unique(values["spoken"]).items()
                if end in indices and flags[indices[end]] == 1}
    if not eligible:
        return 0
    # Keep every approved target, then cover the whole prompt including its tail.
    allowed = {str(key) for key in eligible}
    keys = [int(key) for key in directions if key in allowed][:vocabulary.EDITS]
    rest = [key for key in eligible if key not in keys]
    room = vocabulary.CAPTURE-len(keys)
    if len(rest) > room:
        # Keep the endpoints. Rotate within each interior interval without
        # consuming generation RNG or changing a same-seed comparison.
        seed = (values.get("sampling_manifest") or {}).get("seed", 0)
        phase = int.from_bytes(hashlib.blake2b(str(seed).encode(), digest_size=4).digest(), "big")
        middle = []
        for j in range(room-2):
            start = 1 + j*(len(rest)-2)//(room-2)
            end = 1 + (j+1)*(len(rest)-2)//(room-2)
            middle.append(rest[start + phase % (end-start)])
        rest = [rest[0], *middle, rest[-1]]
    selected = keys + rest
    values["semantic_coverage"] = (len(selected), len(eligible))
    ids = torch.zeros(vocabulary.CAPTURE, dtype=torch.long, device="cpu")
    ids[:len(selected)] = torch.tensor(selected, dtype=torch.long, device="cpu")
    cols = vocabulary.channels(x.shape[-1])
    vectors = torch.full((vocabulary.CAPTURE, len(cols)), 128, dtype=torch.uint8, device=x.device)
    batch = x[0, [eligible[key] for key in selected]][:, cols].float()
    vectors[:len(selected)] = (128 + (127*batch/batch.abs().amax(1, keepdim=True).clamp_min(1e-8)).round()).to(torch.uint8)
    changed = 0
    for key in keys:
        i = eligible[key]
        v = x[0, i].float()
        raw = base64.b64decode(directions[str(key)], validate=True)
        if len(raw) not in (2*len(cols), 2*v.numel()):
            continue
        d = torch.frombuffer(bytearray(raw), dtype=torch.float16).float()
        if d.numel() != v.numel():
            full = torch.zeros(v.numel(), dtype=torch.float32, device="cpu")
            full[cols] = d
            d = full
        if not torch.isfinite(d).all() or d.norm() < 1e-6:
            continue
        if not changed:
            values["steered_prompt"] = x.clone()
        values["steered_prompt"][0, i] = v + (.015*v.norm()) * (d/d.norm()).to(v.device)
        changed += 1
    run.capture("words_v2", ids)
    run.capture("contexts_v2", vectors)
    return changed


def visual(run, state, denoised):
    unpack = getattr(state, "video_of", None)
    if denoised is None or not callable(unpack):
        return
    video = unpack(denoised)[0]
    if video.ndim != 5 or not video.shape[2]:
        return
    n = video.shape[2]
    frames = video[0, :, [0, n//2, n-1]].float()
    grid = torch.nn.functional.adaptive_avg_pool2d(frames, (4, 4))
    grid = grid - grid.mean((1, 2, 3), keepdim=True)
    vector = torch.nn.functional.normalize(grid.flatten(), dim=0).half().cpu()
    if torch.isfinite(vector).all():
        run.capture("visual_v1", vector)


def match(run):
    """Keep only a digest of comparable runs with a resolved seed."""
    import json

    values = getattr(run, "values", None) or {}
    manifest = values.get("sampling_manifest") or {}
    seed = manifest.get("seed")
    media = (manifest.get("inputs") or {}).get("media") or {}
    if any(not item.get("sha256") for group in media.values() for item in group):
        return
    if (not isinstance(seed, int) or seed < 0 or values.get("seed_search") is not None
            or values.get("streaming") is not None):
        return
    # Camera memory evolves on every rating. Compare its realized output.
    # Keep the exact layout draw, other modules and conditioning edits fixed.
    config = dict(manifest)
    config["learned"] = {k: v for k, v in (manifest.get("learned") or {}).items()
                         if k not in ("attention_steering", "shot_camera", "ideas")}
    payload = [config, values.get("spoken"), values.get("camera_key"), values.get("layout_key"),
               (run.learned or {}).get("directions"), (run.learned or {}).get("correction")]
    if values.get("ideas_added"):                        # what was drawn, not the votes it was drawn with
        payload.append(values["ideas_added"])
    try:
        raw = json.dumps(payload, sort_keys=True, allow_nan=False).encode()
    except (TypeError, ValueError):
        return
    digest = hashlib.blake2b(raw, digest_size=16).digest()
    run.capture("match_v1", torch.tensor(list(digest), dtype=torch.uint8, device="cpu"))
