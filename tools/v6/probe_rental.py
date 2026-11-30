"""One pass over a rented GPU box that answers what porting LoRA, the H3 latent upscaler, MXFP8 and SLA needs:
the machine, the kernels it can run (and how fast), the layout of every model file, and ComfyUI plus FunUI 5.x
reference results for each feature, so the native ports can be checked later without the box.

    python tools/v6/probe_rental.py --comfy /path/to/ComfyUI --out /path/to/probe [--base /path/to/cp2]

Each part runs in its own process and writes its own file in --out, so a failure costs one part, not the rest.
No prompt, picture or training data of the box's owner is read: file metadata is reduced to a list of safe fields.
"""

import argparse
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PROMPT = "An apple on a wooden table in soft morning light, the camera slowly circles it, a clock ticks quietly."
SAFE_META = ("format", "modelspec.architecture", "modelspec.implementation", "ss_network_dim", "ss_network_alpha",
             "ss_network_module", "ss_base_model_version", "minimax_h3", "config", "rank", "alpha", "lora")


def comfy_import(a):
    sys.argv = [sys.argv[0]]
    sys.path.insert(0, a.comfy)
    sys.path.insert(1, str(REPO))
    import comfy.options
    comfy.options.enable_args_parsing()
    import comfy.sd  # noqa: F401


def gpu_peak_reset():
    import torch
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()


def gpu_peak():
    import torch
    torch.cuda.synchronize()
    return {"allocated_gb": torch.cuda.max_memory_allocated() / 2**30, "reserved_gb": torch.cuda.max_memory_reserved() / 2**30}


def files_of(a, kind):
    from backend.weights import header
    out = []
    for path in sorted((Path(a.comfy) / "models").rglob("*.safetensors")):
        try:
            keys, meta = header(path)
        except Exception:
            continue
        k, m = set(keys), set(meta or {})
        if kind == "denoiser" and any(x.endswith("video_patch_proj.weight") for x in k):
            out.append(path)
        elif kind == "text_encoder" and "model.embed_tokens.weight" in k:
            out.append(path)
        elif kind == "video_vae" and "minimax_h3_video_vae" in m and any(x.startswith("encoder.") for x in k):
            out.append(path)
        elif kind == "lora" and any(".lora_" in x or "lora_down" in x or "lora_A" in x for x in k):
            out.append(path)
        elif kind == "upscaler" and "latent_upscale" in str(path.parent).lower():
            out.append(path)
    return out


# ---------------------------------------------------------------- parts

def part_env(a):
    import platform
    import torch
    info = {"python": sys.version, "platform": platform.platform(), "torch": torch.__version__, "cuda": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(), "gpu": torch.cuda.get_device_name(0),
            "capability": torch.cuda.get_device_capability(0), "vram_gb": torch.cuda.get_device_properties(0).total_memory / 2**30,
            "cpus": os.cpu_count()}
    for mod in ("triton", "comfy_kitchen", "sageattention", "flash_attn", "xformers", "spas_sage_attn", "safetensors", "numpy"):
        try:
            m = __import__(mod)
            info[mod] = getattr(m, "__version__", "present")
        except Exception as exc:
            info[mod] = f"missing ({type(exc).__name__})"
    for cmd, key in ((["nvidia-smi"], "nvidia_smi"), (["git", "-C", a.comfy, "log", "-1", "--format=%cd %s"], "comfy_commit"),
                     (["ffmpeg", "-version"], "ffmpeg"), ([sys.executable, "-m", "pip", "freeze"], "pip_freeze")):
        try:
            info[key] = subprocess.run(cmd, capture_output=True, text=True, timeout=60).stdout[-6000:]
        except Exception as exc:
            info[key] = f"failed: {exc}"
    info["custom_nodes"] = sorted(p.name for p in (Path(a.comfy) / "custom_nodes").iterdir()) if (Path(a.comfy) / "custom_nodes").is_dir() else []
    comfy_import(a)
    from modules.loaders import mxfp8, sla_attention
    import comfy.model_management as mm
    info["v5_mxfp8_available"] = mxfp8.available(mm.get_torch_device())
    info["v5_sla_triton"] = sla_attention.sla_available()
    info["v5_sla_comfy_kitchen"] = sla_attention.ck_available()
    from comfy.quant_ops import QUANT_ALGOS
    info["comfy_quant_algos"] = sorted(QUANT_ALGOS)
    for name in ("supports_mxfp8_compute", "supports_nvfp4_compute", "supports_fp8_compute"):
        fn = getattr(mm, name, None)
        try:
            info[name] = bool(fn(mm.get_torch_device())) if fn else "absent"
        except Exception as exc:
            info[name] = f"error {exc}"
    return info


def part_files(a):
    from backend.weights import header
    out = {}
    for path in sorted((Path(a.comfy) / "models").rglob("*.safetensors")):
        try:
            keys, meta = header(path)
        except Exception as exc:
            out[str(path)] = {"error": str(exc)}
            continue
        dtypes = {}
        for t in keys.values():
            dtypes[t["dtype"]] = dtypes.get(t["dtype"], 0) + 1
        small = path.stat().st_size < 3 * 2**30
        shown = {k: [t["dtype"], t["shape"]] for k, t in keys.items()
                 if small or ".blocks." not in f".{k}" or any(f"blocks.{i}." in k for i in (0, 1, 2))}
        out[str(path.relative_to(a.comfy))] = {
            "bytes": path.stat().st_size, "tensors": len(keys), "dtypes": dtypes,
            "metadata_fields": sorted(meta or {}),
            "metadata": {k: v[:2000] for k, v in (meta or {}).items() if any(s == k or k.startswith(s) for s in SAFE_META)},
            "keys": shown, "keys_shown": "all" if small else "non-block keys and blocks 0-2"}
    return out


def part_kernels(a):
    import torch
    res = {}
    dev = "cuda"

    def bench(name, fn, flops=None, n=20):
        try:
            fn()
            torch.cuda.synchronize()
            t = time.time()
            for _ in range(n):
                fn()
            torch.cuda.synchronize()
            ms = (time.time() - t) / n * 1000
            res[name] = {"ms": ms, **({"tflops": flops / ms / 1e9} if flops else {})}
        except Exception as exc:
            res[name] = {"error": f"{type(exc).__name__}: {exc}"[:500]}

    M, K, N = 16384, 5120, 5120
    f = 2 * M * K * N
    x = torch.randn(M, K, device=dev, dtype=torch.bfloat16)
    w = torch.randn(N, K, device=dev, dtype=torch.bfloat16)
    bench("bf16_matmul", lambda: x @ w.t(), f)
    xi = torch.randint(-127, 127, (M, K), device=dev, dtype=torch.int8)
    wi = torch.randint(-127, 127, (K, N), device=dev, dtype=torch.int8)
    bench("int8_int_mm", lambda: torch._int_mm(xi, wi), f)
    x8 = x.to(torch.float8_e4m3fn)
    w8 = w.to(torch.float8_e4m3fn)
    one = torch.ones((), device=dev)
    bench("fp8_scaled_mm_tensorwise", lambda: torch._scaled_mm(x8, w8.t(), scale_a=one, scale_b=one, out_dtype=torch.bfloat16), f)
    bench("fp8_scaled_mm_rowwise", lambda: torch._scaled_mm(x8, w8.t(), scale_a=torch.ones(M, 1, device=dev),
                                                           scale_b=torch.ones(1, N, device=dev), out_dtype=torch.bfloat16), f)
    try:
        import comfy_kitchen as ck
        res["comfy_kitchen_functions"] = sorted(n for n in dir(ck) if not n.startswith("_"))
        for name in ("scaled_mm_mxfp8", "scaled_mm_nvfp4", "quantize_mxfp8", "quantize_nvfp4", "int8_linear"):
            res[f"ck_has_{name}"] = hasattr(ck, name)
    except Exception as exc:
        res["comfy_kitchen"] = f"missing: {exc}"
    # mxfp8 and nvfp4 through ComfyUI's own quantized tensor, the way a loaded model calls them
    comfy_import(a)
    try:
        from comfy.quant_ops import QuantizedTensor, QUANT_ALGOS
        res["quant_algos"] = {k: str(v)[:300] for k, v in QUANT_ALGOS.items()}
        for fmt in ("mxfp8", "nvfp4", "float8_e4m3fn"):
            if fmt not in QUANT_ALGOS:
                continue
            try:
                layout = QUANT_ALGOS[fmt]["comfy_tensor_layout"]
                qw = QuantizedTensor.from_float(w, layout, scale="recalculate")
                bench(f"{fmt}_linear_comfy", lambda: torch.nn.functional.linear(x, qw), f)
                err = (torch.nn.functional.linear(x[:256], qw).float() - (x[:256] @ w.t()).float()).abs().mean() / (x[:256] @ w.t()).float().abs().mean()
                res[f"{fmt}_linear_rel_error"] = err.item()
            except Exception as exc:
                res[f"{fmt}_linear_comfy"] = {"error": f"{type(exc).__name__}: {exc}"[:500]}
    except Exception as exc:
        res["comfy_quant"] = f"error: {exc}"[:500]
    # attention at H3-like sizes: 40 heads of 128, video tokens of a 992x576x124 clip and of 1280x768x124
    import torch.nn.functional as F
    from torch.nn.attention import SDPBackend, sdpa_kernel
    for L in (17856, 30720):
        q = torch.randn(1, 40, L, 128, device=dev, dtype=torch.bfloat16)
        fl = 4 * 40 * L * L * 128
        for be in ("FLASH_ATTENTION", "EFFICIENT_ATTENTION", "CUDNN_ATTENTION"):
            def run(be=be):
                with sdpa_kernel(getattr(SDPBackend, be)):
                    F.scaled_dot_product_attention(q, q, q)
            bench(f"sdpa_{be.lower()}_L{L}", run, fl, n=5)
        try:
            from sageattention import sageattn
            bench(f"sageattn_L{L}", lambda: sageattn(q, q, q, tensor_layout="HND"), fl, n=5)
        except Exception as exc:
            res[f"sageattn_L{L}"] = {"error": str(exc)[:200]}
    return res


def _comfy_cond(a):
    import comfy.sd
    import comfy.model_management as mm
    from backend.weights import mapped
    te = files_of(a, "text_encoder")[0]
    clip = comfy.sd.load_text_encoder_state_dicts([mapped(te)], clip_type=comfy.sd.CLIPType.MINIMAX)
    cond = clip.encode_from_tokens_scheduled(clip.tokenize(PROMPT))
    del clip
    mm.cleanup_models()
    mm.soft_empty_cache()
    return cond


def _comfy_model(a, transform=None):
    import comfy.sd
    import comfy.utils
    path = files_of(a, "denoiser")[0]
    sd, meta = comfy.utils.load_torch_file(str(path), return_metadata=True)
    note = transform(sd) if transform else None
    return comfy.sd.load_diffusion_model_state_dict(sd, metadata=meta), note


def _sample(a, model, cond, tag, extra=None):
    import torch
    import comfy.sample
    from comfy_extras import nodes_minimax_h3 as node
    latent, _ = node._empty_av_latent(a.width, a.height, a.length)
    samples = latent["samples"]
    noise = comfy.sample.prepare_noise(samples, 1)
    gpu_peak_reset()
    t = time.time()
    out = comfy.sample.sample(model, noise, a.steps, 1.0, "euler", "simple", cond, [], samples, seed=1)
    secs = time.time() - t
    v, au = out.unbind()
    torch.save({"video": v.cpu(), "audio": au.cpu()}, Path(a.out) / f"latent-{tag}.pt")
    base = Path(a.base) / "comfy-1.pt" if a.base else None
    cmp = {}
    if base and base.exists():
        b = torch.load(base)
        cmp = {k: {"mean_vs_plain_comfy": (b[k].float() - x.float().cpu()).abs().mean().item()} for k, x in (("video", v), ("audio", au))}
    return {"sample_seconds": secs, "per_step": secs / a.steps, **gpu_peak(), **cmp, **(extra or {})}


def part_lora(a):
    """For each LoRA: how its keys map onto H3 (ComfyUI and FunUI 5.x), the merged weight change for a few layers,
    and a full sampling run with it on."""
    import torch
    comfy_import(a)
    import comfy.lora
    import comfy.utils
    from modules.loaders.lora.keys import match
    with torch.inference_mode():
        cond = _comfy_cond(a)
        model, _ = _comfy_model(a)
        res = {}
        for path in files_of(a, "lora"):
            name = path.name
            r = res[name] = {}
            try:
                lora = comfy.utils.load_torch_file(str(path), safe_load=True)
                r["file_keys"] = len(lora)
                r["key_samples"] = sorted(lora)[:12]
                patches, how, dropped, unplaced = match(model, None, lora)
                r.update({"v5_matched_weights": len(patches), "v5_keying": how, "v5_dropped_shape": dropped, "v5_unplaced": unplaced})
                comfy_map = comfy.lora.model_lora_keys_unet(model.model, {})
                plain = comfy.lora.load_lora(comfy.lora_convert.convert_lora(lora), comfy_map, log_missing=False)
                r["comfy_plain_matched_weights"] = len(plain)
                kinds = {}
                for key in patches:
                    kind = key.split("blocks.")[-1].split(".", 1)[-1] if "blocks." in key else key
                    kinds.setdefault(kind, []).append(key)
                r["matched_kinds"] = {k: len(v) for k, v in sorted(kinds.items())}
                picks = [v[len(v) // 2] for v in kinds.values()][:6]
                sd = model.model.state_dict()
                ref = {}
                for key in picks:
                    w = sd[key].to("cuda", torch.float32)
                    merged = comfy.lora.calculate_weight(patches[key] if isinstance(patches[key], list) else [(1.0, patches[key], 1.0, None, None)],
                                                         w.clone(), key)
                    ref[key] = (merged - w).to(torch.bfloat16).cpu()
                torch.save(ref, Path(a.out) / f"lora-delta-{path.stem}.pt")
                r["delta_keys_saved"] = picks
                patched = model.clone()
                patched.add_patches(patches, 1.0)
                r["run"] = _sample(a, patched, cond, f"lora-{path.stem}")
                del patched
            except Exception:
                r["error"] = traceback.format_exc()[-3000:]
            import comfy.model_management as mm
            mm.cleanup_models()
            mm.soft_empty_cache()
    return res


def part_mxfp8(a):
    import torch
    comfy_import(a)
    from modules.loaders import mxfp8
    with torch.inference_mode():
        cond = _comfy_cond(a)
        t = time.time()
        model, note = _comfy_model(a, lambda sd: mxfp8.quantize_state_dict(sd, "cuda"))
        load = time.time() - t
        return {"note": str(note), "load_and_quantize_seconds": load, **_sample(a, model, cond, "mxfp8")}


def part_int8(a):
    import torch
    comfy_import(a)
    from modules.loaders import int8_convrot
    with torch.inference_mode():
        cond = _comfy_cond(a)
        t = time.time()
        model, note = _comfy_model(a, lambda sd: int8_convrot.quantize_state_dict(sd, "cuda"))
        load = time.time() - t
        return {"note": str(note), "load_and_quantize_seconds": load, **_sample(a, model, cond, "int8")}


def part_sla(a):
    import torch
    comfy_import(a)
    from modules.loaders import sla_attention
    res = {}
    with torch.inference_mode():
        cond = _comfy_cond(a)
        model, _ = _comfy_model(a)
        for engine in ("comfy_kitchen", "triton"):
            try:
                patched, note, installed = sla_attention.install_sla(model, engine=engine)
                res[engine] = {"note": note, "installed": installed}
                if installed:
                    res[engine]["run"] = _sample(a, patched, cond, f"sla-{engine}")
                del patched
            except Exception:
                res[engine] = {"error": traceback.format_exc()[-3000:]}
    return res


def part_upscaler(a):
    import torch
    comfy_import(a)
    import comfy.utils
    from modules.models.minimax_h3 import latent_upscaler as up
    res = {}
    src = Path(a.base) / "comfy-1.pt" if a.base else None
    x = torch.load(src)["video"] if src and src.exists() else torch.randn(1, 24, 37, 36, 62)
    res["input_shape"] = list(x.shape)
    for path in files_of(a, "upscaler"):
        r = res[path.name] = {}
        try:
            sd = comfy.utils.load_torch_file(str(path))
            r["is_h3_upscaler"] = up.is_h3_latent_upscaler(sd)
            r["config"] = up.detect_config(up.strip_prefix(dict(sd)))
            with torch.inference_mode():
                for dtype in (torch.float32, torch.bfloat16):
                    m = up.from_state_dict(dict(sd), dtype=dtype).cuda()
                    for scale in (1.5, 2.0):
                        gpu_peak_reset()
                        t = time.time()
                        y = m.funui_latent_upscale(x.to("cuda", dtype), scale)
                        torch.cuda.synchronize()
                        key = f"{str(dtype)[6:]}_x{scale}"
                        r[key] = {"seconds": time.time() - t, "out_shape": list(y.shape), **gpu_peak()}
                        if dtype == torch.float32:
                            torch.save({"input": x, "output": y.cpu(), "scale": scale}, Path(a.out) / f"upscale-{path.stem}-x{scale}.pt")
                    del m
        except Exception:
            r["error"] = traceback.format_exc()[-3000:]
    return res


def part_te(a):
    """Text encoder, layer by layer: ComfyUI's and FunUI's hidden states for the same prompt on this GPU, plus the
    dtype ComfyUI computes each layer in. Compared off the box."""
    import torch
    comfy_import(a)
    import comfy.sd
    import comfy.model_management as mm
    from backend.weights import mapped
    te_path = files_of(a, "text_encoder")[0]
    res, saved = {}, {}

    def hooks(layers, tag):
        hs = []
        for i, layer in enumerate(layers):
            def fn(mod, args, out, i=i):
                x = out[0] if isinstance(out, (tuple, list)) else out
                saved[f"{tag}.{i}"] = x.detach().float().cpu()
                res.setdefault(f"{tag}_dtypes", {})[i] = [str(args[0].dtype) if args and torch.is_tensor(args[0]) else "?", str(x.dtype)]
            hs.append(layer.register_forward_hook(fn))
        return hs

    with torch.inference_mode():
        clip = comfy.sd.load_text_encoder_state_dicts([mapped(te_path)], clip_type=comfy.sd.CLIPType.MINIMAX)
        layers = next(m for n, m in clip.cond_stage_model.named_modules() if n.endswith("layers") and isinstance(m, torch.nn.ModuleList))
        hs = hooks(layers, "comfy")
        cond = clip.encode_from_tokens_scheduled(clip.tokenize(PROMPT))
        for h in hs:
            h.remove()
        saved["comfy.out"] = cond[0][0].float().cpu()
        res["comfy_model_dtype"] = str(getattr(clip.cond_stage_model, "dtype", "?"))
        res["comfy_te_device_dtype"] = str(mm.text_encoder_dtype(mm.get_torch_device()))
        del clip
        mm.cleanup_models()
        mm.soft_empty_cache()
        from v6modules.models.h3.server import load_text_encoder
        from v6modules.models.h3.tokenizer import H3Tokenizer
        te = load_text_encoder(te_path).to("cuda")
        hs = hooks(te.model.layers if hasattr(te, "model") else next(m for n, m in te.named_modules() if n.endswith("layers")), "funui")
        c = te.encode(H3Tokenizer(), PROMPT)
        for h in hs:
            h.remove()
        saved["funui.out"] = c.embeds.float().cpu()
    torch.save(saved, Path(a.out) / "te-layers.pt")
    n = len([k for k in saved if k.startswith("comfy.") and k != "comfy.out"])
    res["per_layer_mean_rel_diff"] = {}
    for i in range(n):
        x, y = saved[f"comfy.{i}"], saved.get(f"funui.{i}")
        if y is not None and x.numel() == y.numel():
            y = y.reshape(x.shape)
            res["per_layer_mean_rel_diff"][i] = ((x - y).abs().mean() / x.abs().mean()).item()
    return res


def part_te2(a):
    """Which int8 path explains the text encoder gap: FunUI's own W8A8, comfy-kitchen's int8_linear inside FunUI's
    model, and float input (W8A16). Each compared per layer with ComfyUI's saved run (te-layers.pt from part te)."""
    import torch
    sys.path.insert(0, str(REPO))
    from backend import quant
    from v6modules.models.h3.server import load_text_encoder
    from v6modules.models.h3.tokenizer import H3Tokenizer
    ref = torch.load(Path(a.out) / "te-layers.pt")
    n = len([k for k in ref if k.startswith("comfy.") and k != "comfy.out"])
    te = load_text_encoder(files_of(a, "text_encoder")[0]).to("cuda")
    layers = te.model.layers
    real_forward = quant.Int8RotLinear.forward
    res = {}

    def ck_forward(self, x):
        import comfy_kitchen as ck
        shape = x.shape
        y = ck.int8_linear(x.reshape(-1, shape[-1]), self.weight, self.weight_scale, self.bias, x.dtype,
                           convrot=bool(self.group), convrot_groupsize=self.group or 256)
        return y.reshape(*shape[:-1], -1)

    for variant in ("funui", "kitchen", "float_input"):
        quant.Int8RotLinear.forward = ck_forward if variant == "kitchen" else real_forward
        quant.Int8RotLinear.exact_input = variant == "float_input"
        got = {}
        hs = [layer.register_forward_hook(lambda m, i, o, k=k: got.__setitem__(k, (o[0] if isinstance(o, (tuple, list)) else o).float().cpu()))
              for k, layer in enumerate(layers)]
        try:
            with torch.inference_mode():
                out = te.encode(H3Tokenizer(), PROMPT).embeds.float().cpu()
            r = res[variant] = {}
            for i in range(n):
                x = ref[f"comfy.{i}"]
                y = got[i].reshape(x.shape)
                r[i] = round(((x - y).abs().mean() / x.abs().mean()).item(), 5)
            x = ref["comfy.out"]
            r["out"] = ((x - out.reshape(x.shape)).abs().mean() / x.abs().mean()).item()
        except Exception:
            res[variant] = {"error": traceback.format_exc()[-2000:]}
        for h in hs:
            h.remove()
    quant.Int8RotLinear.forward, quant.Int8RotLinear.exact_input = real_forward, False
    return res


PARTS = {"te": part_te, "te2": part_te2, "env": part_env, "files": part_files, "kernels": part_kernels, "upscaler": part_upscaler, "lora": part_lora, "mxfp8": part_mxfp8,
         "sla": part_sla, "int8": part_int8}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--comfy", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--base", default="", help="a checkpoint2 output folder: its comfy-1.pt is the plain run to compare with")
    p.add_argument("--parts", default=",".join(PARTS))
    p.add_argument("--part", default="")
    p.add_argument("--width", type=int, default=992)
    p.add_argument("--height", type=int, default=576)
    p.add_argument("--length", type=int, default=124)
    p.add_argument("--steps", type=int, default=8)
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.part:
        sys.path.insert(0, str(REPO))
        try:
            result = PARTS[a.part](a)
        except Exception:
            result = {"error": traceback.format_exc()[-4000:]}
        (out / f"{a.part}.json").write_text(json.dumps(result, indent=1, default=str))
        return
    for part in a.parts.split(","):
        print(f"{time.strftime('%H:%M:%S')} {part} ...", flush=True)
        cmd = [sys.executable, __file__, *sys.argv[1:], "--part", part]
        r = subprocess.run(cmd, cwd=str(REPO), env=dict(os.environ, PYTHONPATH=str(REPO)))
        done = out / f"{part}.json"
        print(f"{time.strftime('%H:%M:%S')} {part}: exit {r.returncode}, "
              f"{'written' if done.exists() else 'NO RESULT'}", flush=True)


if __name__ == "__main__":
    main()
