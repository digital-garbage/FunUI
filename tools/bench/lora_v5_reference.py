"""LoRA, step 1 of 2: the v5 reference. Run with ComfyUI's Python from the ComfyUI folder:
    python tools/bench/lora_v5_reference.py <out dir>
Writes a synthetic LoRA on every SD 1.5 layer (Diffusers names, as kohya writes them) and what
ComfyUI 0.46 with v5's key matching makes with it (CPU, float32). Step 2: tools/bench/lora_parity.py."""
import sys, importlib.util, torch
OUT = sys.argv[1]; sys.argv = [sys.argv[0], "--cpu", "--force-fp32"]
sys.path.insert(0, "/home/user/v6env/comfyui")
import comfy.options
comfy.options.enable_args_parsing()
import comfy.sd, comfy.lora, comfy.utils
from safetensors.torch import save_file
spec = importlib.util.spec_from_file_location("v5keys", "/home/user/ComfyUI-FunPack/modules/loaders/lora/keys.py")
v5keys = importlib.util.module_from_spec(spec); spec.loader.exec_module(v5keys)
torch.set_grad_enabled(False)

model, clip, vae, _ = comfy.sd.load_checkpoint_guess_config("/home/user/v6env/models/sd15.safetensors", output_vae=True, output_clip=True)[:4]
km = comfy.lora.model_lora_keys_unet(model.model, {})
km = comfy.lora.model_lora_keys_clip(clip.cond_stage_model, km)
sd = {**model.model.state_dict(), **{k: v for k, v in clip.cond_stage_model.state_dict().items()}}
g = torch.Generator().manual_seed(7)
lora = {}
seen = set()
ldm = set("lora_unet_" + k[len("diffusion_model."):-len(".weight")].replace(".", "_") for k in model.model.state_dict() if k.startswith("diffusion_model."))
for k, target in sorted(km.items(), key=lambda kv: kv[0] in ldm):     # Diffusers names first, as kohya writes them
    if target in seen:
        continue
    if not (k.startswith("lora_unet_") or k.startswith("lora_te_")) or isinstance(target, tuple):
        continue
    if k.startswith("lora_unet_") and ("_blocks_" not in k and "time_embedding" not in k and "conv_in" not in k):
        continue
    w = sd.get(target)
    if w is None or w.dim() < 2:
        continue
    seen.add(target)
    r = 4
    if w.dim() == 4:
        down = torch.randn(r, *w.shape[1:], generator=g) * 0.05
        up = torch.randn(w.shape[0], r, 1, 1, generator=g) * 0.05
    else:
        down = torch.randn(r, w.shape[1], generator=g) * 0.05
        up = torch.randn(w.shape[0], r, generator=g) * 0.05
    lora[f"{k}.lora_down.weight"], lora[f"{k}.lora_up.weight"] = down.contiguous(), up.contiguous()
    lora[f"{k}.alpha"] = torch.tensor(2.0)
print("lora modules", sum(1 for k in lora if k.endswith(".alpha")))
save_file(lora, f"{OUT}/synthetic_lora.safetensors")
patches, how, dropped, unplaced = v5keys.match(model, clip, lora)
print("v5 matched", len(patches), how, dropped, unplaced)
m2 = model.clone(); m2.add_patches(patches, 0.8)
c2 = clip.clone(); c2.add_patches(patches, 0.6)
res = {}
for tag, cl in (("plain", clip), ("lora", c2)):
    tokens = cl.tokenize("a red bicycle leaning on a brick wall, photo")
    cond = cl.encode_from_tokens(tokens)
    res[f"cond.{tag}"] = cond
m2.patch_model()
gen = torch.manual_seed(42)
noise = torch.randn((1, 4, 32, 32), generator=gen)
res["noise"] = noise
for tag, mm in (("lora", m2.model),):
    for t in (999, 500, 100):
        sigma = mm.model_sampling.sigma(torch.tensor([float(t)]))
        x = noise * sigma.view(1, 1, 1, 1)
        res[f"den.{tag}.t{t}"] = mm.apply_model(x, sigma, c_crossattn=res["cond.lora"])
        res[f"sigma.t{t}"] = sigma
save_file({k: v.contiguous() for k, v in res.items()}, f"{OUT}/v5_ref.safetensors")
print("ok")
