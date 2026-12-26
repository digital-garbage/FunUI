"""MiniMax H3: text to video with sound, natively (ported from ComfyUI's support for it).

The declaration below is all the client and the plan compiler read; the weights and
the run itself live in `server.py`, imported only on the server.
"""

CONTRACT = 2
FAMILY = "h3"
TITLE = "MiniMax H3"
TRAITS = ("video_stream", "video_file", "h3_blocks", "audio_stream", "stages", "shot_prompts", "start_picture", "references", "negative_prompt", "block_rows", "flow_shift", "idea_reader", "steerable")
COMPONENTS = ("denoiser", "text_encoder", "video_vae", "audio_vae")
OUTPUTS = ("video", "audio")
# The floor as the model's own card gives it: 50 euler steps on the simple schedule,
# no CFG, 24 fps, a length on the 17k+5 frame grid (124 frames is about five seconds).
BASELINE = {
    "needs": ["prompt", "size", "length"],
    "defaults": {"width": 1280, "height": 768, "size_grid": [32, 64, 2048], "length": 124, "length_grid": [17, 5], "fps": 24,
                 "steps": 50, "sampler": "euler", "schedule": "simple", "shift": 0.0, "audio_shift": 0.0,
                 "references": {"image": 9, "video": 3, "audio": 3}},             # the most of each kind it reads in one run
}
MODES = {}
# The weight formats the loader in server.py can make at load (besides the stored ones).
WEIGHTS = ("mxfp8", "int8", "int8_fp4", "fp8", "fp8_rot", "fp8_rot_fp4", "fp8_fast")
