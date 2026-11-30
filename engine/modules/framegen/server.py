"""Frame generation at the post station: run.values["pictures"] ([N, H, W, 3] float 0-1) and run.values["fps"] in,
the same with the in-between frames out."""

NAME = "NVIDIA RTX Frame Generation"
MODES = ("LOW", "MEDIUM", "HIGH")
_held = {}


def unavailable():
    try:
        from nvvfx import VideoFrameGeneration
    except (ImportError, ValueError):
        return "the RTX Frame Generation add-on is not installed yet (switch it on in Settings > Modules)"
    if not hasattr(VideoFrameGeneration, "Mode"):
        return "the installed RTX add-on has no frame generation yet (it updates when switched on again)"
    return None


def ngx_hint():
    """Why load() can fail on a rental: the SDK needs the driver's own libnvidia-ngx.so.1, which a container host may not mount."""
    import ctypes
    import sys
    if sys.platform != "linux":
        return ""
    try:
        ctypes.CDLL("libnvidia-ngx.so.1")
        return " The driver's NGX library is present, so check the driver is 570.190+ / 580.82+ / 590.44+ and the card is Turing or newer."
    except OSError:
        return (" This machine has no libnvidia-ngx.so.1 (NVIDIA's driver library the RTX video effects need; some rented GPUs do not "
                "mount it). Rent a host that exposes the full NVIDIA driver (graphics and video capabilities).")


def pack10(x):
    """[3,H,W] float 0-1 -> (H,W) uint32 in the SDK's RGB10A2 layout: R bits 0-9, G 10-19, B 20-29, A 30-31."""
    import torch
    v = (x.clamp(0, 1) * 1023).round().to(torch.int64)
    return (v[0] | (v[1] << 10) | (v[2] << 20) | (3 << 30)).to(torch.uint32)


def unpack10(p):
    """(H,W) uint32 -> [3,H,W] float 0-1."""
    import torch
    v = p.to(torch.int64)
    return torch.stack([v & 1023, (v >> 10) & 1023, (v >> 20) & 1023]).float() / 1023.0


def options(settings):
    mode = settings.get("mode", "MEDIUM")
    if mode not in MODES:
        raise ValueError(f"Frame generation mode {mode!r} is not one of: {', '.join(MODES)}")
    mult = int(settings.get("multiplier", 2))
    if not 2 <= mult <= 4:
        raise ValueError("Frame generation makes x2, x3 or x4 the frames.")
    return {"mode": mode, "multiplier": mult, "tenbit": bool(settings.get("tenbit", False))}


def effect(o, h, w):
    """The loaded effect for these settings and this size, kept between jobs (one at a time)."""
    key = (o["mode"], o["tenbit"], o["multiplier"], h, w)
    got = _held.get("framegen")
    if got is not None and got[0] == key:
        return got[1]
    _held.clear()
    from nvvfx import VideoFrameGeneration
    kw = {"image_encoding": VideoFrameGeneration.ImageEncoding.RGB10A2} if o["tenbit"] else {}
    e = VideoFrameGeneration(getattr(VideoFrameGeneration.Mode, o["mode"]), **kw)
    e.input_width, e.input_height, e.frame_multiplier = w, h, o["multiplier"]
    try:
        e.load()
    except Exception as exc:                  # noqa: BLE001 -- NvVFXError: say what to do, not just the SDK code
        raise ValueError(f"{NAME} could not start ({exc}).{ngx_hint()}") from exc
    _held["framegen"] = (key, e)
    return e


def interpolate(pictures, o, device="cuda", cancel=lambda: None):
    """[N,H,W,3] float 0-1 (any device) -> [N*m - (m-1), H, W, 3] float on the CPU."""
    import torch
    mult, out, last = o["multiplier"], [], None
    n, h, w, _ = pictures.shape
    for k in range(n):
        if k % 8 == 0:
            cancel()
        f = pictures[k].to(device, torch.float32).permute(2, 0, 1).contiguous()
        cur = pack10(f) if o["tenbit"] else f
        if last is not None:
            e = effect(o, h, w)
            for i in range(1, mult):
                res = e.run(last, cur, frame_index=i)
                y = torch.from_dlpack(res.image).clone()      # the effect reuses its buffer: copy before the next call
                out.append((unpack10(y) if o["tenbit"] else y).permute(1, 2, 0).cpu())
        out.append(pictures[k].float().cpu())
        last = cur
    return torch.stack(out)


def post(run) -> None:
    o = options(run.settings)
    why = unavailable()
    if why:
        raise ValueError(f"{NAME} cannot run on this server: {why}.")
    pictures, fps = run.values.get("pictures"), run.values.get("fps")
    if pictures is None or not fps:
        run.note("nothing to do: this model hands no frames to the post station")
        return
    ctx = run.ctx
    device = getattr(ctx, "device", None)
    if device is None or getattr(device, "type", str(device)) != "cuda":
        raise ValueError(f"{NAME} needs an NVIDIA card; this job runs on {device}.")
    n = int(pictures.shape[0])
    if n < 2:
        run.note("a single frame has no in-between frames: left as it is")
        return
    more = interpolate(pictures, o, device, getattr(ctx, "check_cancel", lambda: None))
    run.values["pictures"], run.values["fps"] = more, fps * o["multiplier"]
    run.note(f"x{o['multiplier']} ({o['mode'].lower()}): {n} frames at {fps} fps became {more.shape[0]} at {fps * o['multiplier']} fps")
