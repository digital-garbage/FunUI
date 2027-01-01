"""A video that grows while a run goes on: each finished chunk is encoded as a short segment, and the whole so far is
joined (no re-encoding) with the sound made so far into one MP4 the app can swap in for the shorter one.

Segments use one set of encoder settings, so they join without a seam in the picture; the join itself costs a copy.
"""

import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch


#: In front of ffmpeg: the encoder of a growing video yields to the server's own threads (the page's health checks), so a busy machine does
#: not look gone. A command, not subprocess's preexec_fn: that one runs Python in a copy of this many-threaded process, which can hang for
#: ever before ffmpeg starts, where no time limit reaches it.
_NICE = [shutil.which("nice"), "-n", "10"] if shutil.which("nice") else []


def _run(cmd, limit, **options):
    """ffmpeg, ended after `limit` seconds: a stuck encoder counts as one that failed, so the run never waits on it for ever."""
    try:
        return subprocess.run([*_NICE, *cmd], timeout=limit, **options)
    except subprocess.TimeoutExpired:
        return subprocess.CompletedProcess(cmd, -9, stderr=b"it stopped making progress and was ended")


class LiveVideo:
    def __init__(self, fps, job="", video_args=None):
        from . import server
        self.fps, self.job = int(fps), job
        self.video_args = self._joinable(video_args or server.video_codec_args("h264", False, "high"))          # no reordered frames: every segment starts at time 0, so joined ones keep picture and sound together
        self.others = []                  # what to try when the encoder refuses: (arguments, codec, is it the graphics card's, what to say)
        self.say, self.codec, self.gpu, self.written = None, "h264", False, False
        self.fmt = self._container(self.video_args)            # one container for every segment, whichever encoder writes it
        self.dir = tempfile.TemporaryDirectory(prefix="funui-live-")
        self.segments = []
        self.frames = 0
        self.sent = 0                     # segments already given out by part()
        self.pending = []                 # segments still being encoded: the encoder runs beside the next chunk's steps
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="funui-live")

    def encode_as(self, encode: dict, note=None) -> None:
        """The encoder, codec and quality the save settings ask for, for the segments still to come. A segment is encoded once, in
        that codec, with no reordered frames, so the segments join as they are (never encoded again). The graphics card's encoder
        is tried first when asked for; if it refuses the first segment, every segment goes to the CPU encoder of the same codec, and where
        this ffmpeg cannot write the codec at all, to H.264."""
        from . import server
        codec, quality = encode.get("codec", "h264"), encode.get("quality", "high")
        self.say = note
        ways = [(codec, False, "the graphics card's encoder refused to start, so this streamed video is encoded on the CPU")]
        if encode.get("encoder", "cpu") == "cpu":
            if note:
                note(f"streamed video is encoded on the CPU ({server.NAMES[codec]}): the Video encoder setting is CPU")
        elif codec in server._GPU_ENCODER_REFUSED:
            if note:
                note(f"streamed video is encoded on the CPU: the graphics card's encoder refused to start for {server.NAMES[codec]} earlier in this backend session")
        else:
            ways.insert(0, (codec, True, ""))
        if codec != "h264":
            ways.append(("h264", False, f"the ffmpeg of this backend could not write {server.NAMES[codec]}, so this streamed video is saved as H.264"))
        (self.video_args, self.codec, self.gpu, _said), *self.others = [
            (self._joinable(server.video_codec_args(name, gpu, quality)), name, gpu, said) for name, gpu, said in ways]
        self.fmt = self._container(self.video_args)

    @staticmethod
    def _container(video_args: list) -> str:
        """The container a segment is written in: AV1 goes in mp4, because ffmpeg's mov writer refuses it; the rest in mov."""
        codec = video_args[video_args.index("-c:v") + 1] if "-c:v" in video_args else ""
        return "mp4" if "av1" in codec else "mov"

    @staticmethod
    def _sound(fmt: str) -> list:
        """The sound of a segment, without loss, so segments join without a gap: plain samples, or FLAC in mp4, because an ffmpeg older than
        6.1 cannot write plain samples there (`-strict -2`: older ones call FLAC in mp4 experimental)."""
        return ["-c:a", "flac", "-strict", "-2"] if fmt == "mp4" else ["-c:a", "pcm_s16le"]

    @staticmethod
    def _joinable(args: list) -> list:
        """The encoder's arguments made so that no frame comes out of order: parts joined as they are keep picture and sound together."""
        args = list(args)
        if "libsvtav1" in args:
            i = args.index("-svtav1-params")
            args[i + 1] = args[i + 1] + ":pred-struct=1"          # low delay: each frame follows the one before it
        elif "-bf" not in args:
            args += ["-bf", "0"]
        return args

    def add(self, pictures: torch.Tensor, wav: bytes = b"") -> None:
        """Append frames ([n, H, W, 3], 0..1), with their own sound (a wave file's bytes) when it is given, so a part can be played on its own."""
        from . import server
        n, h, w, _ = pictures.shape
        if n == 0:
            return
        target = Path(self.dir.name) / f"seg{len(self.segments):05d}.{self.fmt}"
        sound = target.with_suffix(".wav")
        if wav:
            sound.write_bytes(wav)

        def build(video_args):
            fmt = target.suffix[1:]
            if wav:
                return [server.ffmpeg_path(), "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
                        "-r", str(self.fps), "-i", "-", "-i", str(sound), "-map", "0:v", "-map", "1:a", *video_args,
                        *self._sound(fmt), "-af", "apad", "-t", f"{n / self.fps:.5f}", "-f", fmt, str(target)]
            return [server.ffmpeg_path(), "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
                    "-r", str(self.fps), "-i", "-", *video_args, "-an", "-f", fmt, str(target)]
        pictures = (pictures.detach().clamp(0, 1) * 255.0).round_().to(torch.uint8).cpu()    # a quarter of the host memory of the floats while it waits
        self._backlog()

        def encode():
            data = pictures.contiguous().numpy().tobytes()
            while True:
                args = self.video_args                          # read now: a refusal by the card, seen by an earlier segment, has moved it to the CPU
                done = _run(build(args), server.encode_limit(n, w, h), input=data, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
                if done.returncode == 0 and target.is_file():
                    if self.gpu and not self.written and self.say:
                        self.say(f"streamed video is encoded by the graphics card's encoder ({server.NAMES[self.codec]})")
                    self.written = True
                    return
                if self.others and args is self.video_args and (self.others[0][1] == self.codec or not self.written):        # refused: this and every later segment go the next way; parts of two codecs do not join
                    if self.gpu:
                        server._GPU_ENCODER_REFUSED.add(self.codec)
                    self.video_args, self.codec, self.gpu, said = self.others.pop(0)
                    if self.say:
                        self.say(f"{said} (ffmpeg: {' '.join(done.stderr.decode(errors='replace').split())[-400:]})")
                    continue
                if args is not self.video_args:                 # another segment already moved it: try again with the new arguments
                    continue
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
        out = root / f"part{self.sent}.{self.fmt}"
        cmd = [server.ffmpeg_path(), "-loglevel", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(listing), "-c", "copy",
               "-strict", "-2", "-f", self.fmt, str(out)]
        done = _run(cmd, 600, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, cwd=root)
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
        done = _run(cmd, 600, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, cwd=root)
        if done.returncode != 0 or not out.is_file():
            raise ValueError("ffmpeg could not join the growing video: " + done.stderr.decode(errors="replace")[-400:])
        return out.read_bytes()

    def close(self) -> None:
        self.pool.shutdown(wait=True, cancel_futures=True)
        self.dir.cleanup()
