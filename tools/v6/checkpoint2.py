"""Checkpoint 2: the H3 baseline in ComfyUI (what v5 runs on) against the native v6 backend, same files,
same seed, on one GPU. Each engine runs in its own process so memory numbers are clean.

    python tools/v6/checkpoint2.py --comfy /path/to/ComfyUI --out /path/to/results [--steps 8 --seeds 1,2]

Writes, for every seed: the final latents of each engine, an mp4 from each, and a summary.json with
times (load, text, sampling, decode), peak GPU memory, and the latent differences: FunUI against
ComfyUI, ComfyUI against an identical second ComfyUI run (GPU kernels are not bit-repeatable), and
ComfyUI against itself with the prompt embedding nudged by 1e-7 (lost when the embedding is bf16).
"""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PROMPT = "An apple on a wooden table in soft morning light, the camera slowly circles it, a clock ticks quietly."


def find_files(comfy: Path) -> dict:
    """Pick the H3 files by what their headers hold, not by name."""
    sys.path.insert(0, str(REPO))
    from backend.weights import header
    found = {"denoiser": [], "text_encoder": [], "video_vae": [], "audio_vae": []}
    for folder in ("diffusion_models", "unet", "checkpoints", "text_encoders", "clip", "vae"):
        for path in sorted((comfy / "models" / folder).rglob("*.safetensors")):
            try:
                keys, meta = header(path)
            except Exception:
                continue
            k, meta = set(keys), set(meta or {})
            if any(x.endswith("video_patch_proj.weight") for x in k) and any(x.endswith("audio_patch_proj.weight") for x in k):
                found["denoiser"].append(str(path))
            elif "model.embed_tokens.weight" in k and "model.layers.0.self_attn.q_norm.weight" in k:
                found["text_encoder"].append(str(path))
            elif "minimax_h3_video_vae" in meta:
                # the base VAE has an encoder; the decode-only finetunes go after it
                found["video_vae"].insert(0 if any(x.startswith("encoder.") for x in k) else len(found["video_vae"]), str(path))
            elif "minimax_h3_audio_vae" in meta:
                found["audio_vae"].append(str(path))
    return found


def comfy_engine(a, files, seed, nudge):
    import torch
    sys.argv = [sys.argv[0]] + (["--cpu"] if a.device == "cpu" else [])
    if a.vram_limit:
        # a smaller card: ComfyUI keeps the rest of this one free, and PyTorch refuses to go past the limit
        total = torch.cuda.get_device_properties(0).total_memory / 2**30
        sys.argv += ["--reserve-vram", f"{total - a.vram_limit:.2f}"]
        torch.cuda.set_per_process_memory_fraction(a.vram_limit / total)
    sys.path.insert(0, a.comfy)
    sys.path.insert(1, str(REPO))
    from backend.weights import mapped, header
    import comfy.options
    comfy.options.enable_args_parsing()
    import comfy.sd, comfy.sample, comfy.utils, comfy.model_management as mm
    from comfy_extras import nodes_minimax_h3 as node
    times = {}
    t = time.time()
    # file-backed tensors, as ComfyUI's own safetensors loading is, so a big file never needs a full RAM copy
    clip = comfy.sd.load_text_encoder_state_dicts([mapped(files["text_encoder"])], clip_type=comfy.sd.CLIPType.MINIMAX)
    tokens = clip.tokenize(PROMPT)
    cond = clip.encode_from_tokens_scheduled(tokens)
    if not nudge:
        torch.save({"embeds": cond[0][0].cpu(), "tags": cond[0][1].get("minimax_token_tags")}, Path(a.out) / "comfy-cond.pt")
    times["text"] = time.time() - t
    if nudge:
        cond = [[c[0] * (1 + 1e-7), c[1]] for c in cond]
    del clip
    mm.cleanup_models()
    mm.soft_empty_cache()
    t = time.time()
    model = comfy.sd.load_diffusion_model_state_dict(mapped(files["denoiser"]), metadata=header(files["denoiser"])[1])
    times["load"] = time.time() - t
    latent, frames = node._empty_av_latent(a.width, a.height, a.length)
    samples = latent["samples"]
    noise = comfy.sample.prepare_noise(samples, seed)
    gpu = torch.cuda.is_available() and a.device != "cpu"
    if gpu:
        torch.cuda.reset_peak_memory_stats()
    t = time.time()
    out = comfy.sample.sample(model, noise, a.steps, 1.0, "euler", "simple", cond, [], samples, seed=seed)
    if gpu:
        torch.cuda.synchronize()
    times["sample"] = time.time() - t
    peak_sample = torch.cuda.max_memory_allocated() if gpu else 0
    video, audio = out.unbind()
    del model
    mm.cleanup_models()
    mm.soft_empty_cache()
    t = time.time()
    vae = comfy.sd.VAE(sd=mapped(files["video_vae"]), metadata=header(files["video_vae"])[1])
    pixels = vae.decode(video)
    del vae
    mm.cleanup_models()
    avae = comfy.sd.VAE(sd=mapped(files["audio_vae"]), metadata=header(files["audio_vae"])[1])
    sound = avae.decode(audio)
    times["rate"] = getattr(avae, "audio_sample_rate_output", None) or avae.audio_sample_rate
    times["decode"] = time.time() - t
    pixels = pixels.reshape(-1, *pixels.shape[-3:])[:frames].float().cpu()
    sound = sound[0].movedim(-1, 0).float().cpu()          # ComfyUI gives (batch, samples, channels)
    return video, audio, pixels, sound, times, peak_sample


def funui_engine(a, files, seed):
    """The real v6 server path: model library, runner, memory manager, H3 module."""
    import torch
    sys.path.insert(0, str(REPO))
    from backend.assets import Assets
    from backend.jobs import Job, RunControl
    from backend.model_files import Library
    from backend.runner import Runner
    from v6modules.models.h3 import server as h3
    root = Path(a.out) / "funui-root"
    lib = Library(root / "models", root / "state", [a.comfy], False)
    lib.scan()
    shas = {}
    for part, path in files.items():
        f = next(f for f in lib.files.values() if str(f.path) == path or str(f.path.resolve()) == str(Path(path).resolve()))
        shas[part] = lib.hash(f)
    assets = Assets(root)
    runner = Runner(lib, assets, a.device)
    if a.vram_limit:
        total = torch.cuda.get_device_properties(0).total_memory
        limit = int(a.vram_limit * 2**30)
        torch.cuda.set_per_process_memory_fraction(limit / total)
        # what the memory manager sees as free on the smaller card: the limit less what PyTorch holds, and never
        # more than the real card has free
        runner.memory.free_bytes = lambda d: min(torch.cuda.mem_get_info(d)[0], limit - torch.cuda.memory_reserved(d))
    gpu = a.device != "cpu" 
    captured, times, marks = {}, {}, {}
    real_denoise, real_encode, real_decode, real_init = h3.H3.denoise, h3.H3.encode, h3.H3.decode, h3.H3.__init__

    def timed(name, fn):
        def inner(*args, **kw):
            if gpu:
                torch.cuda.synchronize()
            t = time.time()
            out = fn(*args, **kw)
            if gpu:
                torch.cuda.synchronize()
            times[name] = time.time() - t
            if name == "sample" and gpu:
                marks["peak_sample"] = torch.cuda.max_memory_allocated()
            return out
        return inner

    def denoise(self, *args, **kw):
        if gpu:
            torch.cuda.reset_peak_memory_stats()
        v, au = timed("sample", real_denoise)(self, *args, **kw)
        captured["video"], captured["audio"] = v, au
        return v, au

    def decode(self, v, au):
        pixels, sound = timed("decode", real_decode)(self, v, au)
        captured["pixels"], captured["sound"], captured["rate"] = pixels, sound, self.audio_vae.sample_rate
        return pixels, sound

    h3.H3.denoise, h3.H3.decode = denoise, decode
    if a.engine == "funui-comfycond":
        # ComfyUI's own text embedding into FunUI's denoiser: separates text encoder from denoiser differences
        saved = torch.load(Path(a.out) / "comfy-cond.pt")

        def encode(self, p):
            own = timed("text", real_encode)(self, p)
            tags = saved["tags"] if saved["tags"] is not None else own.token_tags
            captured["text_diff"] = {"shape_own": list(own.embeds.shape), "shape_comfy": list(saved["embeds"].shape),
                                     "tags_equal": bool(torch.equal(own.token_tags.cpu().reshape(-1), tags.cpu().reshape(-1)))}
            if own.embeds.shape[-2:] == saved["embeds"].shape[-2:]:
                d = (own.embeds.float().cpu().reshape(saved["embeds"].shape) - saved["embeds"].float()).abs()
                captured["text_diff"].update(mean=d.mean().item(), max=d.max().item(), scale=saved["embeds"].float().abs().mean().item())
            return type(own)(saved["embeds"].float().reshape(-1, *own.embeds.shape[-1:]).reshape(*own.embeds.shape[:-2], -1, own.embeds.shape[-1]),
                             tags.reshape(-1).to(own.token_tags.device))
        h3.H3.encode = encode
    else:
        h3.H3.encode = lambda self, p: timed("text", real_encode)(self, p)
    h3.H3.__init__ = lambda self, *x, **k: timed("load", real_init)(self, *x, **k)
    manifest = {"manifest_version": 1, "backend_version": "6.0.0-dev",
                "model": {"family": "h3", "mode": "baseline",
                          "files": {p: {"name": Path(files[p]).name, "sha256": s} for p, s in shas.items()}},
                "inputs": {"prompt": PROMPT, "negative": "", "media": {}},
                "size": {"width": a.width, "height": a.height, "length": a.length, "fps": 24}, "seed": seed,
                "sampling": {"steps": a.steps, "sampler": "euler", "schedule": "simple"}, "settings": {}, "plan": [],
                "hooks": {}, "providers": {"precision": "bf16"}, "timeline": [], "outputs": ["video", "audio"]}

    class Q:
        def _emit(self, event):
            pass

    job = Job(id="checkpoint2", manifest=manifest)
    t = time.time()
    results = runner(job, RunControl(Q(), job))
    times["total"] = time.time() - t
    return captured, times, marks.get("peak_sample", 0), results, job.memory


def save_clip(path, pixels, sound, rate, tag):
    """An mp4 to look at; skipped with a note when this machine has no ffmpeg."""
    sys.path.insert(0, str(REPO))
    from v6modules.models.h3 import server as h3
    try:
        sound = sound.reshape(-1, sound.shape[-1]) if sound.ndim > 2 else sound
        path.write_bytes(h3.mp4_bytes(pixels.float().clamp(0, 1), h3.wav_bytes(sound, int(rate)), 24, tag))
    except Exception as exc:
        print(f"no mp4 for {tag}: {exc}", flush=True)


class Watch:
    """Whole-run peaks, polled: what PyTorch reserved (allocated plus its cache) and what the card reports as used.
    The card's number also holds the CUDA context and any other process on the card."""

    def __init__(self, on: bool):
        import threading
        import torch
        self.on, self.reserved, self.used, self.stop = on, 0, 0, threading.Event()
        if on:
            free, total = torch.cuda.mem_get_info()
            self.base_used = total - free                       # what was in use before this engine started
            self.thread = threading.Thread(target=self._poll, daemon=True)
            self.thread.start()

    def _poll(self):
        import torch
        while not self.stop.is_set():
            free, total = torch.cuda.mem_get_info()
            self.reserved = max(self.reserved, torch.cuda.memory_reserved())
            self.used = max(self.used, total - free)
            self.stop.wait(0.2)

    def done(self) -> dict:
        if not self.on:
            return {}
        self.stop.set()
        self.thread.join()
        return {"peak_reserved_gb": self.reserved / 2**30, "peak_card_used_gb": self.used / 2**30,
                "card_used_before_gb": self.base_used / 2**30}


def run_one(a):
    import torch
    files = json.loads(a.files)
    out = Path(a.out)
    seed = a.seed
    watch = Watch(a.device != "cpu" and torch.cuda.is_available())
    if a.engine.startswith("comfy"):
        with torch.inference_mode():                     # as ComfyUI's own executor runs every node
            video, audio, pixels, sound, times, peak = comfy_engine(a, files, seed, a.engine == "comfy-nudge")
        rate = times.pop("rate")
        torch.save({"video": video.cpu(), "audio": audio.cpu()}, out / f"{a.engine}-{seed}.pt")
        if a.engine == "comfy":
            save_clip(out / f"comfy-{seed}.mp4", pixels, sound, rate, "comfy")
        extra = {}
    else:
        try:
            cap, times, peak, results, memory = funui_engine(a, files, seed)
        except Exception as exc:
            import traceback
            cause = exc.__cause__ or exc.__context__
            (out / f"{a.engine}-{seed}.json").write_text(json.dumps({
                "failed": str(exc), "cause": str(cause)[:2000] if cause else "", "traceback": traceback.format_exc()[-6000:],
                **watch.done()}, indent=1, default=str))
            raise
        torch.save({"video": cap["video"], "audio": cap["audio"]}, out / f"{a.engine}-{seed}.pt")
        save_clip(out / f"{a.engine}-{seed}.mp4", cap["pixels"], cap["sound"], cap["rate"], "funui")
        extra = {"memory_report": memory, **({"text_diff": cap["text_diff"]} if "text_diff" in cap else {})}
    extra.update(watch.done())
    (out / f"{a.engine}-{seed}.json").write_text(json.dumps({"times": times, "peak_allocated_sampling_gb": peak / 2**30, **extra}, indent=1, default=str))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--comfy", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--steps", type=int, default=8)
    p.add_argument("--width", type=int, default=992)
    p.add_argument("--height", type=int, default=576)
    p.add_argument("--length", type=int, default=124)
    p.add_argument("--seeds", default="1,2")
    p.add_argument("--device", default="cuda")
    p.add_argument("--vram-limit", type=float, default=0, help="act as a card with this many GiB")
    p.add_argument("--engines", default="comfy,funui,comfy-nudge,comfy-again",
                   help="also: funui-comfycond (FunUI's denoiser on ComfyUI's text embedding; needs comfy first)")
    p.add_argument("--engine", default="")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--files", default="")
    a = p.parse_args()
    if a.engine:
        return run_one(a)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    found = find_files(Path(a.comfy))
    print("files found:", json.dumps(found, indent=1), flush=True)
    files = {k: v[0] for k, v in found.items() if v}
    if len(files) < 4:
        raise SystemExit("Not all four H3 files were found; see the list above.")
    summary = {"files": files, "settings": vars(a), "runs": {}}
    for seed in [int(s) for s in a.seeds.split(",")]:
        for engine in a.engines.split(","):
            print(f"seed {seed}: {engine} ...", flush=True)
            cmd = [sys.executable, __file__, "--comfy", a.comfy, "--out", a.out, "--steps", str(a.steps),
                   "--width", str(a.width), "--height", str(a.height), "--length", str(a.length), "--device", a.device, "--vram-limit", str(a.vram_limit),
                   "--engine", engine, "--seed", str(seed), "--files", json.dumps(files)]
            r = subprocess.run(cmd, cwd=str(REPO), env=dict(os.environ, PYTHONPATH=str(REPO)))
            if r.returncode != 0:
                summary["runs"][f"{engine}-{seed}"] = {"failed": r.returncode}
                continue
            summary["runs"][f"{engine}-{seed}"] = json.loads((out / f"{engine}-{seed}.json").read_text())
        import torch
        try:
            got = {e: torch.load(out / f"{e}-{seed}.pt") for e in a.engines.split(",") if (out / f"{e}-{seed}.pt").exists()}
            c = got["comfy"]
            diff = lambda x, y, k: {"mean": (x[k].float() - y[k].float()).abs().mean().item(),
                                    "max": (x[k].float() - y[k].float()).abs().max().item()}
            summary["runs"][f"compare-{seed}"] = {k: {**{f"{e}_vs_comfy": diff(c, x, k) for e, x in got.items() if e != "comfy"},
                                                      "scale": c[k].float().abs().mean().item()} for k in ("video", "audio")}
        except Exception as exc:
            summary["runs"][f"compare-{seed}"] = {"error": str(exc)}
        (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary["runs"], indent=1))


if __name__ == "__main__":
    main()
