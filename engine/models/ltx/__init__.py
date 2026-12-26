"""LTX 2.3 and 2.5: text or a first picture to video with sound, natively (ported from ComfyUI's support for it).

The declaration below is all the client and the plan compiler read; the weights and the run itself live in `server.py`,
imported only on the server.
"""

CONTRACT = 2
FAMILY = "ltx"
TITLE = "LTX 2"
WEIGHTS = ("mxfp8", "int8", "int8_fp4", "fp8", "fp8_rot", "fp8_rot_fp4", "fp8_fast")
TRAITS = ("video_file", "stages", "start_picture", "guide_frames", "negative_prompt", "cfg", "idea_reader", "steerable", "sound_layers")
COMPONENTS = ("denoiser", "text_encoder", "text_projection", "video_vae", "audio_vae")
# The projection from the text encoder's states to the denoiser's text: some encoder files and whole checkpoints carry it
# already, so a file of its own is only picked when neither does.
OPTIONAL = ("text_projection",)
OUTPUTS = ("video", "audio")
# The floor is the distilled model's: its 8 noise levels, no CFG. The full model wants about 30 steps of the "ltx"
# schedule at CFG 3. Lengths are on the 8k+1 frame grid (121 frames is five seconds at 24 fps).
BASELINE = {
    "needs": ["prompt", "size", "length"],
    "defaults": {"width": 1280, "height": 704, "size_grid": [32, 64, 4096], "length": 121, "length_grid": [8, 1], "fps": 24,
                 "steps": 8, "sampler": "euler", "schedule": "ltx_distilled", "cfg": 1.0},
}
MODES = {}
