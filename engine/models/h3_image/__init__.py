"""MiniMax H3-Image: text to image, image editing and multi-picture references.

The still-picture sibling of the H3 video model (ported from v5). It shares the text encoder and the 16x latent grid, has no
sound stream and reads at most 16 pictures: the first is the picture to edit (`Picture 1` in the prompt), the others are
references (`Picture 2`, ...). It samples in 6 steps at CFG 1 and works best around 4 to 16 megapixels. The result is a PNG.

The declaration below is all the client and the plan compiler read; the weights and the run itself live in `server.py`.
"""

CONTRACT = 2
FAMILY = "h3_image"
TITLE = "MiniMax H3-Image"
TRAITS = ("picture_stream", "h3_blocks", "start_picture", "references")
COMPONENTS = ("denoiser", "text_encoder", "video_vae")
OUTPUTS = ("picture",)
BASELINE = {
    "needs": ["prompt", "size"],
    "defaults": {"width": 2048, "height": 2048, "size_grid": [16, 16, 16384], "length": 1, "fps": 1,
                 "steps": 6, "sampler": "euler", "schedule": "simple", "references": {"video": 0, "audio": 0}},
}
MODES = {}
# The weight formats the loader in server.py can make at load (besides the stored ones).
WEIGHTS = ("mxfp8", "int8", "fp8")
