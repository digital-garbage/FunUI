"""Small observations from the normal H3 forward pass."""
import base64
import hashlib
import re

import torch


def condition(run, directions):
    values = getattr(run, "values", None) or {}
    x, tags = values.get("prompt"), values.get("text_tags")
    if not callable(values.get("prompt_offsets")) or tags is None or x is None:
        return 0
    placed = values["prompt_offsets"]()
    if not placed:
        return 0
    base, offsets = placed
    text = values["spoken"]
    words = {}
    for match in re.finditer(r"[^\W\d_]{3,}", text):
        word = match[0].casefold()
        if word in {"shot", "the", "and", "from", "with", "into", "that", "this", "for"}:
            continue
        key = int.from_bytes(hashlib.blake2b(word.encode(), digest_size=7).digest(), "big")
        words[key] = None if key in words else match.end()
    indices = {end: base+i for i, (_, end) in enumerate(offsets)}
    selected = [(key, indices[end]) for key, end in words.items() if end in indices][:4]
    if not selected or not (tags[[i for _, i in selected]] == 1).all():
        return 0
    ids = torch.zeros(4, dtype=torch.long, device="cpu")
    vectors = torch.full((4, x.shape[-1]), 128, dtype=torch.uint8, device=x.device)
    changed = 0
    for j, (key, i) in enumerate(selected):
        ids[j] = key
        v = x[0, i].float()
        vectors[j] = (128 + (127*v/v.abs().amax().clamp_min(1e-8)).round()).to(torch.uint8)
        encoded = directions.get(str(key))
        if not encoded:
            continue
        raw = base64.b64decode(encoded, validate=True)
        if len(raw) != 2*v.numel():
            continue
        d = torch.frombuffer(bytearray(raw), dtype=torch.float16).float()
        if not torch.isfinite(d).all() or d.norm() < 1e-6:
            continue
        if not changed:
            values["steered_prompt"] = x.clone()
        values["steered_prompt"][0, i] = v + (.015*v.norm()) * (d/d.norm()).to(v.device)
        changed += 1
    run.capture("words_v1", ids)
    run.capture("contexts_v1", vectors)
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
                         if k not in ("attention_steering", "shot_camera")}
    payload = [config, values.get("spoken"), values.get("camera_key"), values.get("layout_key"),
               (run.learned or {}).get("directions"), (run.learned or {}).get("correction")]
    try:
        raw = json.dumps(payload, sort_keys=True, allow_nan=False).encode()
    except (TypeError, ValueError):
        return
    digest = hashlib.blake2b(raw, digest_size=16).digest()
    run.capture("match_v1", torch.tensor(list(digest), dtype=torch.uint8, device="cpu"))
