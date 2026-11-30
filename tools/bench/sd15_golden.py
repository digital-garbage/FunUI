"""Record ComfyUI's SD 1.5 outputs as golden references for the v6 backend.

Run with a ComfyUI checkout on the path and its Python. Records, at one pinned
ComfyUI version and on the CPU in float32: the text encoder's output for two
prompts, single denoiser calls, two full sampler runs, and a VAE decode and
encode. The v6 backend must reproduce each one (checkpoint 1).

    python tools/bench/sd15_golden.py <comfyui dir> <sd15 .safetensors> <out .safetensors>
"""

import json
import sys
from pathlib import Path


def main(comfy_dir: str, ckpt: str, out: str) -> None:
    sys.path.insert(0, comfy_dir)
    sys.argv = [sys.argv[0], "--cpu", "--force-fp32"]
    import comfy.options
    comfy.options.enable_args_parsing()
    import torch
    import comfy.sd
    import comfy.sample
    import comfy.samplers
    import comfy.utils
    from safetensors.torch import save_file

    torch.manual_seed(0)
    model, clip, vae, _ = comfy.sd.load_checkpoint_guess_config(ckpt, output_vae=True, output_clip=True)

    prompts = {"p": "a red bicycle leaning on a brick wall, photo", "e": ""}
    record = {}
    conds = {}
    for key, text in prompts.items():
        tokens = clip.tokenize(text)
        cond, pooled = clip.encode_from_tokens(tokens, return_pooled=True)
        record[f"clip.{key}.cond"] = cond.float().contiguous()
        record[f"clip.{key}.pooled"] = pooled.float().contiguous()
        conds[key] = [[cond, {"pooled_output": pooled}]]

    latent = torch.zeros(1, 4, 32, 32)
    noise = comfy.sample.prepare_noise(latent, 42)
    record["noise.seed42"] = noise.contiguous()

    # Single denoiser calls: the model's prediction at two noise levels, conditioned on the prompt.
    import comfy.model_management as mm
    mm.load_models_gpu([model])
    inner = model.model
    sampling = inner.model_sampling
    for t in (999, 500):
        sigma = sampling.sigma(torch.tensor([float(t)]))
        x = noise * sigma.view(1, 1, 1, 1)
        out_ = inner.apply_model(x, sigma, c_crossattn=conds["p"][0][0])
        record[f"unet.t{t}.sigma"] = sigma.float()
        record[f"unet.t{t}.denoised"] = out_.float().contiguous()

    runs = {"euler_normal_8": ("euler", "normal", 8), "dpmpp2m_karras_8": ("dpmpp_2m", "karras", 8)}
    for name, (sampler, scheduler, steps) in runs.items():
        samples = comfy.sample.sample(model, noise, steps, 7.0, sampler, scheduler, conds["p"], conds["e"],
                                      latent, denoise=1.0, seed=42, disable_pbar=True)
        record[f"sample.{name}"] = samples.float().contiguous()

    picture = vae.decode(record["sample.euler_normal_8"])
    record["vae.decode"] = picture.float().contiguous()
    record["vae.encode"] = vae.encode(picture[:, :, :, :3]).float().contiguous()

    import comfyui_version
    meta = {"comfyui": comfyui_version.__version__, "torch": torch.__version__, "device": "cpu", "dtype": "float32",
            "checkpoint": Path(ckpt).name, "prompts": json.dumps(prompts), "runs": json.dumps(runs), "cfg": "7.0", "seed": "42",
            "latent": "1x4x32x32"}
    save_file(record, out, metadata=meta)
    print(json.dumps(meta, indent=1))
    print({k: list(v.shape) for k, v in record.items()})


if __name__ == "__main__":
    main(*sys.argv[1:4])
