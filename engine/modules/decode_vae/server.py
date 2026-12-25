"""At the decode station: the picked VAE file decodes the finished video instead of the model's own."""

from pathlib import Path


def decode(run) -> None:
    sha = run.settings.get("file") or ""
    if not sha:
        return
    if getattr(run.hooks.state, "dwd", False):
        run.note("not used: the pi-H3 DWD adapter paints the finished picture itself, so no VAE decodes it")
        return
    model = run.model
    if not hasattr(model, "load_video_decoder"):
        raise ValueError("This model has no separate video decoder to swap.")
    path = Path(run.ctx.model_file(sha))
    key = (getattr(model, "family", ""), "decode_vae", sha)
    (vae, info), parts = run.ctx.extra(key, lambda: model.load_video_decoder(path),
                                       lambda pair: {f"{key[0]}.decode_vae": pair[0]})
    run.values["video_decoder"] = (vae, info)
    run.values["video_decoder_part"] = parts[f"{key[0]}.decode_vae"]
    run.note(f"{path.name} decodes the finished video")
