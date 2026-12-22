"""Post look and watermark: the finishing touches on the finished video.

Ported from v5 (Engine > Post). Every one is off (or neutral) by default. The look (contrast, brightness, saturation, edge smoothing)
is applied to the decoded frames before they are saved; contrast and brightness are measured ONCE on a sample of the whole clip and
applied as one fixed curve (a per-frame auto-level would pump and flicker). The watermark (a text or a picture in one corner) runs last,
so nothing before it can touch the mark. It is part of the saved video, so the Preview shows it too.
"""

CONTRACT = 2
ID = "output_save"
TITLE = "Video saving, look and watermark"
SIDE = "both"
STATION = "post"
MOUNT = "settings.general"
CATEGORY = "post"
AFTER = ["cut_opening"]
STATUS = "proven"
REQUIRES = ["video_stream"]
HOOKS = []

SETTINGS = {
    "quality": {
        "type": "enum", "default": "high",
        "options": [{"value": "standard", "label": "Standard"}, {"value": "high", "label": "High"}, {"value": "maximum", "label": "Maximum"}],
        "label": "Video quality",
        "hint": "How closely the file keeps the picture. Standard: small files, but fine texture can smear. High: clean, bigger file. Maximum: near lossless, large.",
    },
    "codec": {
        "type": "enum", "default": "h264",
        "options": [{"value": "h264", "label": "H.264"}, {"value": "h265", "label": "H.265"}, {"value": "av1", "label": "AV1"}],
        "label": "Codec",
        "hint": "H.264 plays everywhere. AV1: about half the file size at the same look, so results reach your computer about twice as fast; plays in Firefox and Chrome (Safari only on recent Apple chips). H.265 makes smaller files, but Firefox may not play it.",
    },
    "encoder": {
        "type": "enum", "default": "auto",
        "options": [{"value": "auto", "label": "Automatic"}, {"value": "gpu", "label": "GPU encoder"}, {"value": "cpu", "label": "CPU"}],
        "label": "Video encoder",
        "hint": "Automatic and GPU use the graphics card's encoder (NVENC) when it works, else the CPU, so the video is always saved. CPU uses every core.",
    },
    "smoothing": {
        "type": "enum", "default": "off",
        "options": [{"value": "off", "label": "Off"}, {"value": "light", "label": "Light"}, {"value": "strong", "label": "Strong"}],
        "label": "Smooth jagged edges",
        "hint": "Smooths jagged edges by softening only high-contrast ones. Bypassed while Clarity sharpens the video.",
    },
    "auto_contrast": {
        "type": "bool", "default": False,
        "label": "Auto contrast",
        "hint": "Stretches the darkest and brightest levels toward black and white, by at most 15% each. Measured once over the clip, so it never flickers.",
    },
    "auto_brightness": {
        "type": "bool", "default": False,
        "label": "Auto brightness",
        "hint": "Moves the midtones toward a middle level, within a mild range. Measured once over the clip.",
    },
    "saturation": {
        "type": "float", "default": 1.0, "min": 0.5, "max": 1.5, "step": 0.05, "ui": "slider",
        "label": "Colour strength",
        "hint": "1 leaves the colours as they are; below 1 mutes them, above 1 makes them stronger.",
    },
    "watermark": {
        "type": "enum", "default": "off",
        "options": [{"value": "off", "label": "Off"}, {"value": "text", "label": "Text"}, {"value": "picture", "label": "Picture"}],
        "label": "Watermark",
        "hint": "Adds a text or a picture in one corner of the finished video. It is part of the saved video, so the Preview shows it too.",
    },
    "watermark_text": {
        "type": "text", "default": "", "label": "Watermark text", "when": {"watermark": "text"},
        "required": "the watermark is set to Text, but no text is written. Write one, or set Watermark to Off.",
        "hint": "The words to show. They are scaled to the width below, whatever their length.",
    },
    "watermark_colour": {
        "type": "color", "default": "#ffffff", "label": "Text colour", "when": {"watermark": "text"},
        "hint": "The colour of the text.",
    },
    "watermark_picture": {
        "type": "path", "default": "", "label": "Watermark picture", "when": {"watermark": "picture"},
        "required": "the watermark is set to Picture, but no picture is picked. Pick one, or set Watermark to Off.",
        "hint": "Press Choose file to pick a picture, or type the path of one on this computer. A transparent PNG keeps its transparency.",
    },
    "watermark_size": {
        "type": "float", "default": 18.0, "min": 5.0, "max": 60.0, "step": 1.0, "ui": "slider", "label": "Width", "unit": "% of the video's width",
        "when": {"watermark": ["text", "picture"]},
        "hint": "How wide the mark is. It never takes more than half the video's height.",
    },
    "watermark_corner": {
        "type": "enum", "default": "bottom-right", "label": "Corner", "when": {"watermark": ["text", "picture"]},
        "options": [{"value": "top-left", "label": "Top left"}, {"value": "top-right", "label": "Top right"},
                    {"value": "bottom-left", "label": "Bottom left"}, {"value": "bottom-right", "label": "Bottom right"}],
        "hint": "Which corner of the video the mark sits in.",
    },
    "watermark_margin": {
        "type": "float", "default": 2.0, "min": 0.0, "max": 20.0, "step": 0.5, "ui": "slider", "label": "Distance from the edge", "unit": "% of the video's width",
        "when": {"watermark": ["text", "picture"]},
        "hint": "How far the mark stays from the edges. The outline is kept inside it.",
    },
    "watermark_opacity": {
        "type": "float", "default": 0.6, "min": 0.05, "max": 1.0, "step": 0.05, "ui": "slider", "label": "Opacity", "when": {"watermark": ["text", "picture"]},
        "hint": "1 is solid, lower lets the video show through.",
    },
    "watermark_outline": {
        "type": "float", "default": 0.0, "min": 0.0, "max": 20.0, "step": 0.5, "ui": "slider", "label": "Outline size", "unit": "% of the mark's height",
        "when": {"watermark": ["text", "picture"]},
        "hint": "0 draws no outline. For a picture the outline follows its shape, so it suits a transparent PNG.",
    },
    "watermark_outline_colour": {
        "type": "color", "default": "#000000", "label": "Outline colour", "when": {"watermark": ["text", "picture"]},
        "hint": "The colour of the outline.",
    },
    "watermark_outline_opacity": {
        "type": "float", "default": 1.0, "min": 0.05, "max": 1.0, "step": 0.05, "ui": "slider", "label": "Outline opacity", "when": {"watermark": ["text", "picture"]},
        "hint": "1 is solid, lower lets the video show through the outline. Only used when the outline size is above 0.",
    },
}
