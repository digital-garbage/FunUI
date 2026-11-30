"""LoRA, step 2 of 2: the native module against the v5 reference (tools/bench/lora_v5_reference.py).
    python tools/bench/lora_parity.py <out dir>
Measured 2026-11-30: 345 of 345 weights matched; denoiser calls within 1e-5 of v5. The text encoder differs by
3e-3 (of 33): ComfyUI keeps that encoder in fp16 and rounds the merged weight there; FunUI adds in float32."""
import sys
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from safetensors.torch import load_file
from engine.models.sd15.server import SD15
from engine.modules.lora import server as lora_server
from backend.hooks import RunHooks
from backend.modules import ModuleRun
torch.set_grad_enabled(False)
D = Path(sys.argv[1])
ref = load_file(str(D / "v5_ref.safetensors"))
m = SD15(sys.argv[2] if len(sys.argv) > 2 else "/home/user/v6env/models/sd15.safetensors")
cond0, _ = m.encode("a red bicycle leaning on a brick wall, photo")
print("plain cond vs v5 plain", float((cond0 - ref["cond.plain"]).abs().max()))
hooks = RunHooks()
ctx = type("C", (), {"model_file": staticmethod(lambda sha: D / "synthetic_lora.safetensors")})()
settings = {"on": True, "count": 1, "file_1": "a" * 64, "strength_1": 0.8, "text_strength_1": 0.6}
run = ModuleRun("lora", settings, hooks, ctx, model=m)
lora_server.load(run)
print(run.notes)
cond, _ = m.encode("a red bicycle leaning on a brick wall, photo")
print("lora cond vs v5", float((cond - ref["cond.lora"]).abs().max()), "effect", float((ref["cond.lora"] - ref["cond.plain"]).abs().max()))
for t in (999, 500, 100):
    sigma = ref[f"sigma.t{t}"]
    out = m.model_call(ref["noise"] * sigma.view(1, 1, 1, 1), sigma, ref["cond.lora"])
    r = ref[f"den.lora.t{t}"]
    print(t, "denoised vs v5", float((out - r).abs().max()), "scale", float(r.abs().max()))
hooks.close()
out0 = m.model_call(ref["noise"] * ref["sigma.t500"].view(1, 1, 1, 1), ref["sigma.t500"], ref["cond.lora"])
print("after close, lora effect gone:", float((out0 - ref["den.lora.t500"]).abs().max()))
cond_after, _ = m.encode("a red bicycle leaning on a brick wall, photo")
print("after close cond == plain:", torch.equal(cond_after, cond0))
