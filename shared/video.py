"""How a video made from RGB pictures says what its colours mean, the same for every file FunUI writes."""

#: ffmpeg turns RGB into video colours with the BT.601 matrix. Without this note a player assumes BT.709 for a picture 720 lines high
#: or more, and every colour is a little off (200,60,40 is shown as 213,73,40).
COLOURS = ("-colorspace", "smpte170m", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv")

#: A whole picture every 48 frames: a player that starts or seeks in the middle has at most two seconds to work through, not ten.
KEYFRAMES = ("-g", "48")
