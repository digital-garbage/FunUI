"""A video that grows while a run goes on: each finished chunk is encoded as a short segment, and the whole so far is
joined (no re-encoding) with the sound made so far into one MP4 the app can swap in for the shorter one.

Segments use one set of encoder settings, so they join without a seam in the picture; the join itself costs a copy.
"""

import os
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch


def _gently():
    """The encoder of a growing video yields to the server's own threads (the page's health checks), so a busy machine does not look gone."""
    try:
        os.nice(10)
    except (AttributeError, OSError):
        pass


class LiveVideo:
    def __init__(self, fps, job="", video_args=None):
        from . import server
        self.fps, self.job = int(fps), job
        self.video_args = video_args or server.video_codec_args("h264", False, "high")
        if "libx264" in self.video_args and "-bf" not in self.video_args:
            self.video_args = [*self.video_args, "-bf", "0"]          # no reordered frames: every segment starts at time 0, so joined ones keep picture and sound together
        self.dir = tempfile.TemporaryDirectory(prefix="funui-live-")
        self.segments = []
        self.frames = 0
        self.sent = 0                     # segments already given out by part()
        self.pending = []                 # segments still being encoded: the encoder runs beside the next chunk's steps
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="funui-live")

    def encode_as(self, encode: dict) -> None:
        """The codec and quality the save settings ask for, for the segments still to come. Always the CPU encoder: segments joined as
        they are need the same encoder throughout, and the graphics card's may be missing or busy. The finished file is then written
        again by `transcode` when the save settings ask for another encoder or codec."""
        from . import server
        codec = encode.get("codec", "h264")
        codec = "h264" if codec == "av1" else codec          # AV1 reorders frames on its own: parts joined as they are stay H.264
        args = server.video_codec_args(codec, False, encode.get("quality", "high"))
        if "libx264" in args and "-bf" not in args:
            args = [*args, "-bf", "0"]
        if "libx265" in args and "-bf" not in args:
            args = [*args, "-bf", "0"]
        self.video_args = args

    def add(self, pictures: torch.Tensor, wav: bytes = b"") -> None:
        """Append frames ([n, H, W, 3], 0..1), with their own sound (a wave file's bytes) when it is given, so a part can be played on its own."""
        from . import server
        n, h, w, _ = pictures.shape
        if n == 0:
            return
        target = Path(self.dir.name) / f"seg{len(self.segments):05d}.mov"
        sound = target.with_suffix(".wav")
        if wav:
            sound.write_bytes(wav)
            cmd = [server.ffmpeg_path(), "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
                   "-r", str(self.fps), "-i", "-", "-i", str(sound), "-map", "0:v", "-map", "1:a", *self.video_args,
                   "-c:a", "pcm_s16le", "-af", "apad", "-t", f"{n / self.fps:.5f}", "-f", "mov", str(target)]
        else:
            cmd = [server.ffmpeg_path(), "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
                   "-r", str(self.fps), "-i", "-", *self.video_args, "-an", "-f", "mov", str(target)]
        pictures = (pictures.detach().clamp(0, 1) * 255.0).round_().to(torch.uint8).cpu()    # a quarter of the host memory of the floats while it waits
        self._backlog()

        def encode():
            data = pictures.contiguous().numpy().tobytes()
            done = subprocess.run(cmd, input=data, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, preexec_fn=_gently)
            if done.returncode != 0 or not target.is_file():
                raise ValueError("ffmpeg could not encode a part of the growing video: " + done.stderr.decode(errors="replace")[-400:])
        self.pending.append(self.pool.submit(encode))
        self.segments.append(target)
        self.frames += n

    def part(self, upto=None, wait=True) -> bytes:
        """The segments added since the last part, joined as they are (no re-encoding) into one small MP4 with their sound. The app
        joins the parts on its own computer."""
        from . import server
        if wait:
            self.wait()
        upto = len(self.segments) if upto is None else upto
        fresh = self.segments[self.sent:upto]
        if not fresh:
            return b""
        root = Path(self.dir.name)
        listing = root / f"part{self.sent}.txt"
        listing.write_text("".join(f"file '{p.name}'\n" for p in fresh))
        out = root / f"part{self.sent}.mov"
        cmd = [server.ffmpeg_path(), "-loglevel", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(listing), "-c", "copy",
               "-f", "mov", str(out)]
        done = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, cwd=root, preexec_fn=_gently)
        if done.returncode != 0 or not out.is_file():
            raise ValueError("ffmpeg could not join a part of the growing video: " + done.stderr.decode(errors="replace")[-400:])
        self.sent = upto
        data = out.read_bytes()
        out.unlink(missing_ok=True)
        return data

    BACKLOG = 2                           # segments that may wait for the encoder: past that, the run waits, so host memory stays bounded

    def _backlog(self) -> None:
        """Waits for the oldest encodes while more than BACKLOG are still queued: chunks made faster than they encode must not pile up
        their pictures in host memory (a long chunk is gigabytes)."""
        while sum(1 for f in self.pending if not f.done()) >= self.BACKLOG:
            next(f for f in self.pending if not f.done()).result()

    def send_later(self, send) -> None:
        """The segments added so far go out as one part, by the encoder's own thread once they are encoded: the run goes on with the next
        chunk at once instead of waiting for the encode and the hand-over. `send(data, frames)`; parts go out in order."""
        upto, frames = len(self.segments), self.frames

        def task():                                 # one worker: every segment added before this is already encoded
            data = self.part(upto=upto, wait=False)
            if data:
                send(data, frames)
        self.pending.append(self.pool.submit(task))

    def wait(self) -> None:
        """Every segment added so far is encoded (an encoder failure is raised here)."""
        pending, self.pending = self.pending, []
        for job in pending:
            job.result()

    def snapshot(self, wav: bytes = b"") -> bytes:
        """The whole video so far as one MP4, with `wav` as its sound (trimmed to the picture's length) when given."""
        from . import server
        if not self.segments:
            raise ValueError("Nothing has been made yet.")
        self.wait()
        root = Path(self.dir.name)
        listing = root / "list.txt"
        listing.write_text("".join(f"file '{p.name}'\n" for p in self.segments))
        out = root / "snapshot.mp4"
        cmd = [server.ffmpeg_path(), "-loglevel", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(listing)]
        if wav:
            sound = root / "sound.wav"
            sound.write_bytes(wav)
            cmd += ["-i", str(sound), "-map", "0:v", "-map", "1:a", "-c:a", "aac", "-b:a", "192k", "-t", f"{self.frames / self.fps:.4f}"]
        cmd += ["-c:v", "copy", "-metadata", f"comment=funui_job={self.job}", "-movflags", "+faststart", str(out)]
        done = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, cwd=root, preexec_fn=_gently)
        if done.returncode != 0 or not out.is_file():
            raise ValueError("ffmpeg could not join the growing video: " + done.stderr.decode(errors="replace")[-400:])
        return out.read_bytes()

    def transcode(self, data: bytes, encode: dict, note=None) -> bytes:
        """The finished video again in the encoder, codec and quality the save settings ask for (the growing parts are always CPU
        H.264, so they join as they are). A choice that is already what the parts are is left alone; when no encoder can write it the
        H.264 video is kept and `note` says so."""
        from . import server
        encode = {"encoder": "cpu", "codec": "h264", "quality": "high", **(encode or {})}
        if encode["encoder"] == "cpu" and encode["codec"] == "h264":
            return data
        root = Path(self.dir.name)
        source, out = root / "final_in.mp4", root / "final_out.mp4"
        source.write_bytes(data)
        why = None
        for gpu in ([True] if encode["encoder"] != "cpu" and encode["codec"] not in server._GPU_ENCODER_REFUSED else []) + [False]:
            cmd = [server.ffmpeg_path(), "-loglevel", "error", "-y", "-i", str(source), "-map", "0:v", "-map", "0:a?",
                   *server.video_codec_args(encode["codec"], gpu, encode["quality"]), "-c:a", "copy",
                   "-metadata", f"comment=funui_job={self.job}", "-movflags", "+faststart", str(out)]
            done = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, preexec_fn=_gently)
            if done.returncode == 0 and out.is_file():
                if why and note:
                    note(f"the GPU encoder could not write the video ({why}); saved on the CPU instead")
                return out.read_bytes()
            why = done.stderr.decode(errors="replace")[-300:].strip().replace("\n", " | ")
        if note:
            note(f"the video could not be written as {encode['codec'].upper()} ({why}); it is saved as H.264 instead")
        return data

    def close(self) -> None:
        self.pool.shutdown(wait=True, cancel_futures=True)
        self.dir.cleanup()
