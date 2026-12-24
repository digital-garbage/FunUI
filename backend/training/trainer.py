"""The LoRA trainer: one run at a time, started with a frozen request (the model's files, the items' assets with their captions, the settings).

The request is everything a run needs, so a client can send it and go away: the run is followed by its record, which survives a restart.
A run is a thread that holds the runner's exclusive lock (a generation job and a training run never share the card). Pause and a
preview stop make the run end with its state on disk; carrying on starts a new thread that picks the state up.
"""

from __future__ import annotations

import gc
import hashlib
import importlib
import json
import math
import logging
import threading
import time
from pathlib import Path

import torch

from . import lora as L
from . import media
from .runbook import RunBook

log = logging.getLogger(__name__)

MAX_ITEMS = 5000
DEFAULTS = {
    "name": "funui_lora", "steps": 500, "learning_rate": 0.0001, "rank": 16, "algorithm": "LoRA", "optimizer": "AdamW", "loss": "MSE",
    "grad_accumulation": 1, "resolution": 512, "frames": 33, "fps": 0.0, "start": "start",
    "trigger": "", "postfix": "", "seed": 0, "lora_dtype": "bf16", "gradient_checkpointing": True,
    "swap_blocks": 0, "preview_every": 0, "save_every": 0, "resume": "", "text_precision": "",
}
RANGES = {"steps": (1, 100000), "learning_rate": (1e-7, 1.0), "rank": (1, 128), "grad_accumulation": (1, 256),
          "resolution": (64, 2048), "frames": (1, 1025), "fps": (0.0, 120.0), "swap_blocks": (0, 128), "preview_every": (0, 100000),
          "save_every": (0, 100000)}
CHOICES = {"start": ("start", "middle"), "lora_dtype": ("bf16", "fp32"),
           "optimizer": tuple(L.OPTIMIZERS), "loss": tuple(L.LOSSES), "algorithm": ("LoRA", "LoHa", "LoKr", "OFT")}
MAX_SEED = 2 ** 53 - 1          # what the page can hold as a whole number
MAX_NAME = 200                  # bytes: a file name holds 255, and "_step100000_2.safetensors.part" has to fit behind it
FLAGS = ("gradient_checkpointing",)
TEXTS = ("name", "trigger", "postfix", "resume", "text_precision")


class TrainError(ValueError):
    """Something the person can act on, in a sentence."""


class Paused(Exception):
    def __init__(self, reason: str, step: int):
        super().__init__(f"paused at step {step}")
        self.reason, self.step = reason, step


class Stopped(Exception):
    pass


class _Control:
    """What a job context asks of its control, for a run that has no queue entry."""

    def __init__(self, book: RunBook):
        self.book = book

    def check_cancel(self):
        if self.book.stop_requested():
            raise Stopped()

    def progress(self, done, total, stage="sample"):
        pass

    def briefing(self, question):
        pass


def settings_of(raw) -> dict:
    """The settings, checked: a value out of range is refused by name, never quietly swapped."""
    given = dict(raw or {}) if isinstance(raw, dict) else {}
    unknown = sorted(set(given) - set(DEFAULTS) - {"use", "preview_strength"})
    if unknown:
        raise TrainError(f"There is no training setting {unknown[0]!r}.")
    out = dict(DEFAULTS)
    for key, value in given.items():
        if key in DEFAULTS:
            out[key] = value
    for key in FLAGS:
        if not isinstance(out[key], bool):
            raise TrainError(f"{key} is on or off.")
    for key in TEXTS:
        if not isinstance(out[key], str):
            raise TrainError(f"{key} is text.")
    for key, (lo, hi) in RANGES.items():
        v = out[key]
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not lo <= v <= hi:
            raise TrainError(f"{key} must be a number from {lo} to {hi}.")
        if key not in ("learning_rate", "fps"):
            if v != int(v):
                raise TrainError(f"{key} must be a whole number.")
            out[key] = int(v)
    if isinstance(out["seed"], bool) or not isinstance(out["seed"], int) or not 0 <= out["seed"] <= MAX_SEED:
        raise TrainError(f"seed must be a whole number from 0 to {MAX_SEED}.")
    for key, options in CHOICES.items():
        if out[key] not in options:
            raise TrainError(f"{key} is one of {', '.join(options)}.")
    if out["text_precision"] not in ("", "fp32", "bf16", "fp16"):
        raise TrainError("text_precision is fp32, bf16 or fp16.")
    if not out["name"].strip():
        raise TrainError("Give the LoRA a name.")
    if len(L.safe_stem(out["name"]).encode("utf-8")) > MAX_NAME:
        raise TrainError("The name of the LoRA is too long for a file. Make it shorter.")
    if out["algorithm"] == "OFT" and out["rank"] < 2:
        raise TrainError("OFT needs a rank of 2 or more: with 1 it cannot change the model.")
    return out


def with_parts(caption: str, trigger: str, postfix: str) -> str:
    """The caption with the prefix and postfix around it, comma separated."""
    parts = [p.strip() for p in (trigger, caption, postfix)]
    return ", ".join(p for p in parts if p)


def _normal(value):
    """Tensors copied, so autograd may keep them; lists, tuples, dicts and named tuples are walked."""
    if isinstance(value, torch.Tensor):
        return value.clone()
    if hasattr(value, "_fields"):
        return type(value)(*[_normal(v) for v in value])
    if isinstance(value, (list, tuple)):
        return type(value)(_normal(v) for v in value)
    if isinstance(value, dict):
        return {k: _normal(v) for k, v in value.items()}
    return value


class Trainer:
    def __init__(self, runner, assets, library, state: Path):
        self.runner, self.assets, self.library = runner, assets, library
        self.root = Path(state) / "train"
        self.checkpoints = self.root / "checkpoints"
        self.book = RunBook(self.root / "runs", resumable=lambda run: L.has_checkpoint(self.checkpoints, run))
        self.cache = self.root / "cache"
        self.lock = threading.Lock()
        self.closed = lambda: ""                  # why nothing may start now (the server is restarting), set by the server
        self.thread = None
        self.loras = Path(library.own) / "loras"

    # --- what this server can train
    def families(self) -> dict:
        out = {}
        for family, (_decl, package) in self.runner.families.items():
            try:
                module = importlib.import_module(f"{package}.training")
            except ImportError:
                continue
            out[family] = module
        return out

    def info(self) -> dict:
        return {"families": {f: {"title": m.NAME, "step": m.STEP, "algorithms": list(getattr(m, "ALGORITHMS", ("LoRA",)))}
                             for f, m in self.families().items()},
                "state": self.book.state(), "loras": str(self.loras)}

    # --- checking a request
    def check_settings(self, request) -> tuple:
        """-> (module, settings): all that can be told before the set's files are here. Raises TrainError saying what to fix."""
        if not isinstance(request, dict):
            raise TrainError("A training request is an object.")
        model = request.get("model") if isinstance(request.get("model"), dict) else {}
        family = model.get("family")
        module = self.families().get(family)
        if module is None:
            raise TrainError(f"This server cannot train the model family {family!r}." if family else "The request names no model family.")
        files = model.get("files") if isinstance(model.get("files"), dict) else {}
        for part in ("denoiser", "text_encoder", "video_vae", "audio_vae"):
            f = files.get(part)
            if not isinstance(f, dict) or not isinstance(f.get("sha256"), str):
                raise TrainError(f"The request has no {part.replace('_', ' ')} file.")
        cfg = settings_of(request.get("settings"))
        problems = []
        problems += Facts(module).problems(cfg)
        if problems:
            raise TrainError("; ".join(problems[:4]))
        return module, cfg

    def check(self, request) -> tuple:
        """-> (module, settings, items). Raises TrainError saying what to fix."""
        module, cfg = self.check_settings(request)
        items = request.get("items")
        if not isinstance(items, list) or not items:
            raise TrainError("The training set has nothing in it to learn from.")
        if len(items) > MAX_ITEMS:
            raise TrainError(f"A run takes at most {MAX_ITEMS} items.")
        clean = []
        for i, item in enumerate(items):
            if not isinstance(item, dict) or item.get("kind") not in ("image", "video"):
                raise TrainError(f"Item {i + 1} is not a picture or a clip.")
            sha = item.get("asset")
            try:
                self.assets.check_name(sha)
            except ValueError as exc:
                raise TrainError(f"Item {i + 1} has no valid asset name") from exc
            if not self.assets.has(sha):
                raise TrainError(f"Item {i + 1} ({item.get('name') or sha[:8]}) never reached the server.")
            clean.append({"asset": sha, "kind": item["kind"], "name": str(item.get("name") or "")[:200], "caption": str(item.get("caption") or "")[:5000]})
        return module, cfg, clean

    # --- running
    def start(self, request) -> str:
        """Check the request and begin. Returns the run's id. Raises TrainError."""
        module, cfg, items = self.check(request)
        closed = self.closed()
        if closed:
            raise TrainError(closed)
        with self.lock:
            if self.thread is not None and self.thread.is_alive() and self.book.state() in ("paused", "done", "stopped", "error"):
                self.thread.join(15)                       # the record says it is over; the thread is only letting go of the card
            if self.thread is not None and self.thread.is_alive():
                raise TrainError("A training run is going on already. Wait for it, or stop it first.")
            if self.book.state() in ("training", "previewing"):
                raise TrainError("A training run is going on already. Wait for it, or stop it first.")
            now = self.book.snapshot()
            if now["state"] == "paused" and now["run"] != cfg["resume"]:
                raise TrainError(f"The training of {now['name']} is paused at step {now['step']}. Carry it on or stop it first.")
            resume = None
            if cfg["resume"]:
                try:
                    resume = L.load_checkpoint(self.checkpoints, cfg["resume"])
                except ValueError as exc:
                    now = self.book.snapshot()
                    if now["run"] == cfg["resume"] and now["state"] in ("done", "training"):
                        return cfg["resume"]                 # a second request to carry on a run that already went on: the first one stands
                    raise TrainError(str(exc)) from None
                made = resume.get("made") or {}
                if any(k in made and made[k] != cfg[k] for k in ("algorithm", "rank")):       # known now, not after the models are loaded
                    raise TrainError(f"This training was begun with {made.get('algorithm')}, rank {made.get('rank')}, and can only be carried on with the same. "
                                     "Set them back in the Train step, or stop this training and start a new one.")
            run = self.book.begin(str(request.get("set") or ""), cfg["name"], cfg["steps"], cfg,
                                  {"run": cfg["resume"], "loss": resume["loss"], "times": resume.get("times"), "seconds": resume.get("seconds")} if resume else None)
            self.thread = threading.Thread(target=self._work, args=(module, request, cfg, items, run, resume), daemon=True, name="funui-train")
            self.thread.start()
        return run

    def busy(self) -> bool:
        """Whether a run is going on (a paused one holds nothing: its state is on disk)."""
        return self.book.state() == "training"

    def set_aside(self, wait: float = 30.0) -> bool:
        """Pause a run that is going on, so it can be carried on after a restart; one that has not learned a step yet simply ends.
        False when it did neither in time and has no earlier pause to go back to."""
        self.pause() if self.book.losses() else self.stop()
        end = time.monotonic() + wait
        while self.busy() and time.monotonic() < end:
            time.sleep(0.1)
        return not self.busy() or self.book.waiting.is_file()

    def pause(self) -> bool:
        return self.book.request_pause()

    def stop(self) -> bool:
        was_paused = self.book.state() == "paused"
        now = self.book.snapshot()
        stopped = self.book.request_stop()
        if stopped and was_paused:
            self.discard(now["run"])
        return stopped

    def discard(self, run: str) -> None:
        """A run that is over keeps neither its saved state nor its preview file."""
        L.forget_checkpoint(self.checkpoints, run)
        for path in L.previews_of(self.loras, run):
            try:
                path.unlink()
            except OSError:
                pass
        self._rescan()

    def forget(self, run: str) -> bool:
        gone = self.book.forget(run)
        if gone:
            L.forget_checkpoint(self.checkpoints, run)
        return gone

    def files_of(self, record) -> list:
        """The files a run left in the loras folder: its finished LoRA, the copies saved along the way (name_stepN) and its preview."""
        record = record or {}
        found = L.copies_of(self.loras, record.get("run") or "", L.safe_stem(record.get("name") or ""))
        final = record.get("lora") or ""
        if final and (self.loras / final).is_file():
            found.setdefault(final, None)
        return sorted(found, key=lambda f: (0, 0, f) if f == final else (1, found[f], f) if found[f] is not None else (2, 0, f))

    def lora_path(self, name: str):
        p = self.loras / name
        return p if Path(name).name == name and p.is_file() else None

    def _rescan(self) -> None:
        try:
            self.library.scan()
            threading.Thread(target=self.library.hash_all, daemon=True, name="funui-hash-lora").start()
        except Exception:                                      # noqa: BLE001 -- the file is there either way; the list catches up on the next look
            log.exception("could not look at the model folders after saving a LoRA")

    def _save(self, state: dict, name: str, cfg: dict, set_name: str, run: str, preview_of: str = "") -> str:
        meta = {"software": "FunUI", "run": run, "training_set": set_name, "algorithm": cfg["algorithm"], "rank": cfg["rank"], "steps": cfg["steps"], "trigger": cfg["trigger"]}
        if preview_of:
            meta["preview_of"] = preview_of
        file = L.save_lora(self.loras, state, name, meta, over=next(iter(L.previews_of(self.loras, preview_of)), None))
        self._rescan()
        return file

    def _work(self, module, request, cfg, items, run, resume):
        book = self.book
        set_name = str(request.get("set") or "")
        try:
            self._take_the_card(resume)
            try:
                self._run(module, request, cfg, items, run, resume, set_name)
            finally:
                self.runner.exclusive.release()
        except Stopped:
            book.finish("stopped")
            self.discard(run)
        except Paused:
            pass                                               # the state is on disk; the record says paused
        except torch.OutOfMemoryError:
            book.finish("error", error="The card ran out of memory. Make the size or the number of frames smaller, or leave 'Save memory' on.")
        except Exception as exc:                               # noqa: BLE001 -- recorded for the page, which shows it
            log.exception("training failed")
            book.finish("error", error=f"{type(exc).__name__}: {exc}" if not isinstance(exc, (TrainError, ValueError)) else str(exc))
        finally:
            gc.collect()
            if self.runner.device.type == "cuda":
                torch.cuda.empty_cache()

    def _take_the_card(self, resume) -> None:
        """Wait for the card in short turns, so Stop still works; a run being carried on can be paused again as well."""
        if self.runner.exclusive.acquire(blocking=False):
            return
        self.book.say("Waiting for the running job to finish")
        while not self.runner.exclusive.acquire(timeout=0.5):
            if self.book.stop_requested():
                raise Stopped()
            if resume and self.book.pause_requested() and self.book.back_to_pause():
                raise Paused("user", int(resume["step"]))

    def _context(self, run: str):
        from ..hooks import RunHooks
        from ..runner import JobContext
        r = self.runner
        dtype = torch.float32 if r.device.type == "cpu" else torch.bfloat16
        ctx = JobContext(run, r.memory, r.device, dtype, _Control(self.book), r.library, r.assets, r.cache, hooks=RunHooks(), stations=None, extras=r.extras)
        r.memory.new_job()
        return ctx

    def _cached(self, kind: str, parts, make):
        """What an item encodes to, kept on disk for the next run: same file, same settings, same weights give the same answer."""
        path = self.cache / f"{kind}-{hashlib.sha256(json.dumps(parts, default=str).encode()).hexdigest()[:24]}.pt"
        if path.is_file():
            try:
                return torch.load(path, weights_only=False), True
            except Exception:                                  # noqa: BLE001 -- a damaged file: encode again
                pass
        value = make()
        try:
            self.cache.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp")
            torch.save(value, tmp)
            tmp.replace(path)
        except Exception as exc:                               # noqa: BLE001 -- the cache is only a speed-up
            log.warning("could not keep %s in the cache: %s", kind, exc)
        return value, False

    def _run(self, module, request, cfg, items, run, resume, set_name):
        book = self.book
        ctx = self._context(run)

        def say(message, state=None):
            if book.stop_requested():
                raise Stopped()
            book.say(message, state)

        files = request["model"]["files"]
        weights_kind = request["model"].get("weights", "stored")
        precision = cfg["text_precision"] or ("fp32" if ctx.device.type == "cpu" else "bf16")
        # -- the data, looked at before the models load
        family = module.Training
        paths = [self.assets.path(i["asset"]) for i in items]
        say(f"Reading {len(items)} items")
        sizes = []
        for item, path in zip(items, paths):
            try:
                sizes.append(media.size_of(path, item["kind"]))
            except Exception as exc:                           # noqa: BLE001
                raise TrainError(f"{item['name'] or item['asset'][:8]} cannot be read: {exc}") from exc
        buckets = media.buckets_for([w / h for w, h in sizes], cfg["resolution"], family.step)
        frames, rate = family.frames(cfg["frames"]), cfg["fps"] or family.fps
        clips = [(p, i["name"] or i["asset"][:8]) for p, i in zip(paths, items) if i["kind"] == "video"]
        if clips:
            lengths = [(media.frames_at(p, rate), name) for p, name in clips]
            shortest, which = min(lengths)
            if shortest < frames:
                fit = family.fit(shortest)
                if fit < 1:
                    short = [name for n, name in lengths if family.fit(n) < 1]
                    named = ", ".join(short[:5]) + (f" and {len(short) - 5} more" if len(short) > 5 else "")
                    raise TrainError(f"too short to train on (at {rate:g} fps the shortest has {shortest} frame{'' if shortest == 1 else 's'}): {named}. Take {'it' if len(short) == 1 else 'them'} out of the set")
                book.say(f"the shortest clip, {which}, gives {shortest} frames at {rate:g} fps, so every clip is read for {fit} frames and not {frames}")
                frames = fit
        adapter = family(ctx, files, weights_kind, say=say)
        texts = [with_parts(i["caption"], cfg["trigger"], cfg["postfix"]) for i in items]
        vae_ids = (files["video_vae"]["sha256"], files["audio_vae"]["sha256"])
        data, hits = [], 0
        with torch.no_grad():
            for number, (item, path, size, text) in enumerate(zip(items, paths, buckets, texts), 1):
                say(f"Preparing {number} of {len(items)}")
                shape = [item["asset"], item["kind"], list(size), frames, rate, cfg["start"], adapter.family, media.READS, *vae_ids]
                (video, audio), hit = self._cached("latent", shape, lambda: tuple(t.clone() for t in adapter.encode_item(path, item["kind"], size, frames, rate, cfg["start"], media)))
                cond, hit_text = self._cached("text", [text, files["text_encoder"]["sha256"], precision, adapter.family], lambda: _normal(adapter.encode_text(text, precision)))
                hits += hit and hit_text
                data.append({"video": video.clone(), "audio": audio.clone(), "cond": _normal(cond)})
        log.info("prepared %d items, %d entirely from the cache", len(items), hits)
        for part in ("h3.text", "h3.vae", "h3.audio"):
            if part in adapter.names:
                try:
                    ctx.memory.release(adapter.names[part])
                except Exception:                              # noqa: BLE001 -- a part that was never brought over has nothing to give back
                    pass
        gc.collect()
        # -- the learning
        say("Training", "training")
        state, paused = self._learn(adapter, data, cfg, run, set_name, resume)
        if paused is not None:
            preview = self._save(state, f"{cfg['name']}_preview", cfg, set_name, run, preview_of=run)
            book.paused(paused.reason, paused.step, preview)
            log.info("paused at step %d (%s); the LoRA so far is %s", paused.step, paused.reason, preview)
            raise paused
        file = self._save(state, cfg["name"], cfg, set_name, run)
        self.discard(run)
        book.finish("done", lora=file)

    def _learn(self, adapter, data, cfg, run, set_name, resume):
        """The loop. -> (the LoRA's tensors, the Paused that ended it or None)."""
        book, ctx = self.book, adapter.ctx
        device = ctx.device
        steps, accum, seed = cfg["steps"], cfg["grad_accumulation"], cfg["seed"]
        lora_dtype = L.DTYPES[cfg["lora_dtype"]]
        shapes = [tuple(data[0]["video"].shape), tuple(data[0]["audio"].shape)]
        with adapter.denoiser([torch.Size(shapes[0]), torch.Size(shapes[1])], waiting=cfg["swap_blocks"]) as net:
            lora, held = L.make(cfg["algorithm"], adapter.targets(net), cfg["rank"], cfg["rank"], lora_dtype, device, seed), ()
            try:
                log.info("%s on %d layers, rank %d, %.1fM trainable values", cfg["algorithm"], len(lora.names), cfg["rank"], lora.count() / 1e6)
                optimizer = L.optimizer_for(cfg["optimizer"], lora.parameters(), cfg["learning_rate"])
                criterion = L.loss_for(cfg["loss"])
                first = 0
                if resume:
                    lora.restore(resume["lora"])
                    if not L.carry_on(optimizer, resume, cfg["optimizer"], cfg["learning_rate"]):
                        log.info("the optimizer is another one now: %s begins without what the earlier one remembered", cfg["optimizer"])
                    first = int(resume["step"])
                    log.info("carrying on from step %d", first)
                hooks = [L.checkpoint_hook()] if cfg["gradient_checkpointing"] else None
                if cfg["swap_blocks"]:
                    blocks = adapter.blocks(net)
                    swap, held = L.swap_hook(blocks, cfg["swap_blocks"], device, bool(cfg["gradient_checkpointing"]))
                    hooks = [swap]
                    log.info("%d blocks wait in system memory and visit the card one at a time", len(held))
                amp = device.type == "cuda"                                 # on a processor the model runs in float32 as it is
                save_every = int(cfg["save_every"])
                preview_every = int(cfg["preview_every"])
                made = {k: cfg[k] for k in L.MADE_WITH}

                def keep(done):
                    L.save_checkpoint(self.checkpoints, run, lora, optimizer, done, book.losses(), book.times(), book.spent(), made)

                for step in range(first, steps):
                    began = time.perf_counter()
                    total = 0.0
                    for k in range(accum):
                        i = step * accum + k
                        gen = torch.Generator().manual_seed(seed + i)
                        pick = int(torch.randperm(len(data), generator=gen)[0])
                        level = 0.05 + 0.95 * torch.rand((1,), generator=gen).item()
                        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                            loss = adapter.loss(net, data[pick], level, seed + i * 1000, criterion, hooks)
                        (loss / accum).backward()
                        total += float(loss.item())
                        del loss
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    value = total / accum
                    if not math.isfinite(value):
                        raise FloatingPointError(f"The loss became {value} at step {step + 1}: lower the learning rate and start again.")
                    book.step(value, time.perf_counter() - began)
                    if book.stop_requested():
                        raise Stopped()
                    done = step + 1
                    if done < steps:
                        if save_every and done % save_every == 0:
                            name = self._save(lora.state(), f"{cfg['name']}_step{done}", cfg, set_name, run)
                            log.info("saved %s at step %d", name, done)
                            keep(done)
                            book.bank(done, name)          # a server that is cut off from here on finds this training paused at this step
                        paused = None
                        if book.pause_requested():
                            paused = Paused("user", done)
                        elif preview_every and done % preview_every == 0:
                            paused = Paused("preview", done)
                        if paused is not None:
                            keep(done)
                            return lora.state(), paused
                return lora.state(), None
            finally:
                lora.remove()
                if held:
                    ctx.memory.take_back(net)              # the next user of the model gets all of it on the card, not the part that visited


class Facts:
    """The family's own facts, read without loading anything."""

    def __init__(self, module):
        self.module = module

    def problems(self, cfg):
        out = []
        if cfg.get("algorithm", "LoRA") not in getattr(self.module, "ALGORITHMS", ("LoRA",)):
            out.append(f"{self.module.NAME} trains a LoRA; {cfg['algorithm']} is not available for it")
        step = getattr(self.module, "STEP", 32)
        if cfg["resolution"] % step:
            out.append(f"the size must be a multiple of {step}")
        return out
