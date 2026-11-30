"""Compare the native SD 1.5 path with ComfyUI's golden outputs (checkpoint 1).

    python tools/v6/sd15_parity.py <sd15 .safetensors> <golden .safetensors> [--json out.json]
"""

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch  # noqa: E402
from safetensors.torch import load_file  # noqa: E402

from backend.sampling import guidance, schedules, steppers  # noqa: E402
from v6modules.models.sd15.server import SD15  # noqa: E402


def diff(a, b):
    a, b = a.float(), b.float()
    err = (a - b).abs()
    scale = b.abs().max().clamp(min=1e-8)
    return {"max_abs": float(err.max()), "mean_abs": float(err.mean()), "rel": float(err.max() / scale),
            "cos": float(torch.nn.functional.cosine_similarity(a.flatten(), b.flatten(), dim=0))}


def main(ckpt, golden_path, out=None):
    torch.set_grad_enabled(False)
    g = load_file(golden_path)
    t0 = time.time()
    m = SD15(ckpt)
    res = {"load_s": round(time.time() - t0, 1)}
    meta = json.loads(__import__("safetensors").safe_open(golden_path, "pt").metadata()["prompts"])
    conds = {}
    for key, text in meta.items():
        c, p = m.encode(text)
        conds[key] = c
        res[f"clip.{key}.cond"] = diff(c, g[f"clip.{key}.cond"])
        res[f"clip.{key}.pooled"] = diff(p, g[f"clip.{key}.pooled"])
    gen = torch.manual_seed(42)
    noise = torch.randn((1, 4, 32, 32), generator=gen, dtype=torch.float32, layout=torch.strided, device="cpu")
    res["noise.seed42"] = diff(noise, g["noise.seed42"])
    noise = g["noise.seed42"]
    for t in (999, 500):
        sigma = g[f"unet.t{t}.sigma"]
        res[f"unet.t{t}.sigma"] = diff(m.sampling.sigma(torch.tensor([float(t)])), sigma)
        x = noise * sigma.view(1, 1, 1, 1)
        res[f"unet.t{t}.denoised"] = diff(m.model_call(x, sigma, conds["p"]), g[f"unet.t{t}.denoised"])
    runs = {"euler_normal_8": ("euler", "normal"), "dpmpp2m_karras_8": ("dpmpp_2m", "karras")}
    for (name, (sampler, sched)), together in [(r, t) for r in runs.items() for t in (False, True)]:
        sigmas = schedules.SCHEDULES[sched](m.sampling, 8)
        latent = m.latent_in(torch.zeros(1, 4, 32, 32))
        x = m.sampling.start_noise(sigmas[0], noise, latent)
        den = guidance.cfg(m.model_call, conds["p"], conds["e"], 7.0, together=together)
        t1 = time.time()
        x = steppers.STEPPERS[sampler](den, x, sigmas)
        tag = name + (".batched" if together else "")
        res[f"sample.{tag}.seconds"] = round(time.time() - t1, 1)
        res[f"sample.{tag}"] = diff(m.latent_out(x), g[f"sample.{name}"])
    pic = m.decode(g["sample.euler_normal_8"])
    res["vae.decode"] = diff(pic, g["vae.decode"])
    res["vae.encode"] = diff(m.encode_image(g["vae.decode"]), g["vae.encode"])
    text = json.dumps(res, indent=1)
    print(text)
    if out:
        Path(out).write_text(text)


if __name__ == "__main__":
    args = sys.argv[1:]
    out = None
    if "--json" in args:
        i = args.index("--json")
        out = args[i + 1]
        args = args[:i] + args[i + 2:]
    main(*args, out=out)
