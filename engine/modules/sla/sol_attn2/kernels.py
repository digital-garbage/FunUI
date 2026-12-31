"""Starts the compiled Sol-Attn2 kernels (core.cubin, prep.cubin) through the graphics driver. Nothing is compiled on the machine.

For every 128 query tokens and head the key blocks (64 tokens each) whose score lies `beta` sigmas above the row's average are computed
in full, in 4-bit arithmetic; every other block counts as its average. The blocks of `prefix` and the neighbours of the query's own
place are always computed in full.
"""

import ctypes
import json
import logging
import math
import sys
from pathlib import Path

import torch

log = logging.getLogger(__name__)
HERE = Path(__file__).resolve().parent
CARD = (12, 0)                      # RTX PRO 6000 (Blackwell) and RTX 5090; the compiled files run on nothing else
HEAD_DIM = 128
Q_ROWS, K_ROWS = 128, 64            # tokens in a query and in a key block
WORKSPACE = 52352                   # sizeof(Scratch) in fragments.cuh: shared memory of one core block
MAX_WORKSPACE = 8                   # CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES
NAMES = {"core": ("core", "_ZN6sol12010full4_coreENS_4ArgsE"),
         "pack_k": ("prep", "_ZN6sol1207pack_qkILb0EEEvPK13__nv_bfloat16PhS4_Pfiiii"),
         "pack_q": ("prep", "_ZN6sol1207pack_qkILb1EEEvPK13__nv_bfloat16PhS4_Pfiiii"),
         "pack_v": ("prep", "_ZN6sol1206pack_vILb0EEEvPK13__nv_bfloat16PhPS1_iii"),
         "pack_v_centers": ("prep", "_ZN6sol1206pack_vILb1EEEvPK13__nv_bfloat16PhPS1_iii")}


class CoreArgs(ctypes.Structure):
    """struct Args of core.cu, field for field."""
    _fields_ = [(n, ctypes.c_void_p) for n in ("q", "k", "v", "a", "kc", "vc", "stats", "out", "words", "basis", "denom")] + \
               [(n, ctypes.c_int) for n in ("tq", "tk", "h", "nq", "nb", "groups", "sink")] + [("beta", ctypes.c_float), ("tail_delta", ctypes.c_float)]


class Driver:
    """The few calls of the CUDA driver that load a compiled file and start its kernels, on one card."""

    def __init__(self, index: int, lib=None):
        self.lib = lib or (ctypes.WinDLL("nvcuda.dll") if sys.platform == "win32" else ctypes.CDLL("libcuda.so.1"))
        self.functions = {}
        device, self.context = ctypes.c_int(), ctypes.c_void_p()
        self.call("cuInit", 0)
        self.call("cuDeviceGet", ctypes.byref(device), int(index))
        self.call("cuDevicePrimaryCtxRetain", ctypes.byref(self.context), device)       # the context PyTorch works in
        with self:
            modules = {}
            for key, (file, name) in NAMES.items():
                if file not in modules:
                    image = (HERE / f"{file}.cubin").read_bytes()
                    modules[file] = ctypes.c_void_p()
                    self.call("cuModuleLoadData", ctypes.byref(modules[file]), image)
                function = ctypes.c_void_p()
                self.call("cuModuleGetFunction", ctypes.byref(function), modules[file], name.encode())
                self.functions[key] = function
            self.call("cuFuncSetAttribute", self.functions["core"], MAX_WORKSPACE, WORKSPACE)

    def call(self, name, *args):
        code = getattr(self.lib, name + ("_v2" if name in ("cuCtxPushCurrent", "cuCtxPopCurrent") else ""))(*args)
        if code:
            raise RuntimeError(f"the graphics driver refused {name} with error {code}")

    def __enter__(self):
        self.call("cuCtxPushCurrent", self.context)

    def __exit__(self, *_):
        self.call("cuCtxPopCurrent", ctypes.byref(ctypes.c_void_p()))

    def launch(self, key, grid, stream, *args, shared=0):
        """One kernel over `grid` (blocks, heads), 256 threads a block, on PyTorch's current stream."""
        values = [a if isinstance(a, ctypes.Structure) else ctypes.c_int(a) if isinstance(a, int) else
                  ctypes.c_void_p(None if a is None else a.data_ptr()) for a in args]
        pointers = (ctypes.c_void_p * len(values))(*(ctypes.addressof(v) for v in values))
        size = [ctypes.c_uint(n) for n in (*grid, 1, 256, 1, 1, shared)]
        self.call("cuLaunchKernel", self.functions[key], *size, ctypes.c_void_p(stream), pointers, None)


_drivers, _verdicts = {}, {}


def _driver(device) -> Driver:
    index = device.index if device.index is not None else torch.cuda.current_device()
    if index not in _drivers:
        _drivers[index] = Driver(index)
    return _drivers[index]


def attention(q, k, v, beta: float, prefix: int = 0, driver=None, stream=None, stages=None):
    """q [1, Tq, H, 128], k and v [1, Tk, H, 128], contiguous bf16 on one card -> (output like q, the kept blocks as bits
    [H, ceil(Tq / 128), ceil(Tk / 2048)]). `stages`, a dict, receives what each step made."""
    (_, tq, h, d), tk = q.shape, k.shape[1]
    if d != HEAD_DIM or k.shape != (1, tk, h, d) or v.shape != k.shape or q.shape[0] != 1 or min(tq, tk, h) < 1:
        raise ValueError(f"Sol-Attn2 cannot take queries {tuple(q.shape)}, keys {tuple(k.shape)} and values {tuple(v.shape)}")
    if any(t.dtype != torch.bfloat16 or t.device != q.device or not t.is_contiguous() or t.data_ptr() % 16 for t in (q, k, v)):
        raise ValueError("Sol-Attn2 needs contiguous bf16 tensors on one card")
    driver = driver or _driver(q.device)
    stream = torch.cuda.current_stream(q.device).cuda_stream if stream is None else stream
    nq, nb = -(-tq // Q_ROWS), -(-tk // K_ROWS)
    groups = -(-nb // 128)
    padded = groups * 2

    def room(*dims, dtype=torch.uint8):
        return torch.empty((h, *dims), device=q.device, dtype=dtype)

    q4, anchors = room(nq * 8, 1152), room(nq, 1152)
    k4, v4, k_centers = room(nb, 4608), room(nb, 4608), room(padded, 4608).zero_()
    v_centers = room(padded, 4608)
    q_mean, k_mean, v_mean = room(nq, 2, d, dtype=torch.float32), room(nb, d, dtype=torch.float32), room(nb, d, dtype=torch.bfloat16)
    with driver:
        driver.launch("pack_k", (nb, h), stream, k, k4, k_centers, k_mean, tk, h, nb, padded)
        driver.launch("pack_v", (nb, h), stream, v, v4, v_mean, tk, h, nb)
        driver.launch("pack_q", (nq * 2, h), stream, q, q4, anchors, q_mean, tq, h, nq * 2, 0)
        driver.launch("pack_v_centers", (padded, h), stream, v_mean, v_centers, None, nb, h, padded)
    stats = _row_stats(q_mean, k_mean)
    out, words = torch.empty_like(q), room(nq, -(-nb // 32), dtype=torch.int32)
    last = tk - K_ROWS * (nb - 1)
    pointers = [t.data_ptr() for t in (q4, k4, v4, anchors, k_centers, v_centers, stats, out, words)]
    args = CoreArgs(*pointers, None, None, tq, tk, h, nq, nb, groups, -(-min(prefix, tk) // K_ROWS), float(beta), math.log2(last / K_ROWS) / SL2)
    with driver:
        driver.launch("core", (nq, h), stream, args, shared=WORKSPACE)
    if stages is not None:
        stages.update({"the test input": torch.stack((q, k, v)), "pack_k": (k4, k_centers, k_mean), "pack_v": (v4, v_mean), "pack_q": (q4, anchors, q_mean),
                       "pack_v_centers": v_centers, "choice of blocks": words})
    return out, words


SL2 = float.fromhex("0x1.0527dcp-9")          # as in fragments.cuh: log2(e) / (sqrt(128) * 64)


def _row_stats(q_mean, k_mean):
    """Average and spread of the block scores of each query row, without making the scores: [H, rows, 2]."""
    was = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        with torch.autocast(q_mean.device.type, enabled=False):
            query = q_mean[:, :, 0] + q_mean[:, :, 1]
            mean = k_mean.mean(1, keepdim=True)
            centered = k_mean - mean
            spread = torch.bmm(centered.mT, centered).div_(k_mean.shape[1])
            return torch.stack(((query * mean).sum(-1), torch.bmm(query, spread).mul_(query).sum(-1).clamp_min_(0).sqrt_()), -1).contiguous()
    finally:
        torch.backends.cuda.matmul.allow_tf32 = was


def count_kept(words):
    """How many blocks the bits of `words` name, as a tensor on the card."""
    x = words - ((words >> 1) & 0x55555555)
    x = (x & 0x33333333) + ((x >> 2) & 0x33333333)
    return ((x + (x >> 4)) & 0x0F0F0F0F).contiguous().view(torch.uint8).sum()


def reference(q, k, v, words):
    """The same attention in fp32 for a given choice of blocks: kept blocks in full, each other one as its average, counted as often as
    it has tokens."""
    q, k, v = (t[0].transpose(0, 1).float() for t in (q, k, v))
    h, tk, d = k.shape
    nb = -(-tk // K_ROWS)
    bit = torch.arange(32, device=words.device, dtype=torch.int32)
    kept = ((words[..., None] >> bit) & 1).flatten(-2)[..., :nb].bool().repeat_interleave(Q_ROWS, 1)[:, :q.shape[1]]
    ids = torch.arange(tk, device=k.device) // K_ROWS
    count = torch.bincount(ids, minlength=nb).to(k.dtype)
    k_mean, v_mean = (torch.zeros(h, nb, d, device=k.device).index_add_(1, ids, t) / count[:, None] for t in (k, v))
    scale = d ** -0.5
    far = (q @ k_mean.mT * scale + count.log()).masked_fill(kept, -torch.inf)
    near = (q @ k.mT * scale).masked_fill(~kept[..., ids], -torch.inf)
    weights = torch.cat((far, near), -1).softmax(-1)
    return (weights @ torch.cat((v_mean, v), 1)).transpose(0, 1)[None]


def _sample(device, tokens=2085, heads=4):
    """Queries that look for the keys of their own block, with tokens that differ enough for one in the wrong place to show; the last
    block is a short one."""
    make = torch.Generator().manual_seed(7)
    blocks = -(-tokens // K_ROWS)
    draw = lambda rows, size: torch.randn(1, blocks, rows, heads, HEAD_DIM, generator=make) * size
    place = lambda x: x.reshape(1, -1, heads, HEAD_DIM)[:, :tokens].contiguous().to(device, torch.bfloat16)
    shared = draw(1, 0.5)
    return place(shared + draw(K_ROWS, 0.8)), place(shared + draw(K_ROWS, 0.8)), place(draw(1, 0.25) + draw(K_ROWS, 1.0))


def _digest(made) -> int:
    """One number for the exact bytes of a step's tensors."""
    total = 0
    for t in made if isinstance(made, tuple) else (made,):
        x = t.contiguous().view(torch.uint8).flatten().long()
        total = (total * 31 + int((x * (torch.arange(len(x), device=x.device) % 251 + 1)).sum())) % 2 ** 61
    return total


def _first_wrong_step(device, run) -> str:
    """Which step of the test first makes other bytes than NVIDIA's code does when it is worked out by hand (kernels.json has those)."""
    stages = {}
    q, k, v = _sample(device)
    run(q, k, v, 1.0, prefix=128, stages=stages)
    for name, right in json.loads((HERE / "kernels.json").read_text())["test"].items():
        if name in stages and _digest(stages[name]) != right:
            return f"; the first step that differs is {name}"
    return "; every step before the last is right"


def check(device, run=attention) -> str:
    """"" when the kernels on this card answer as the fp32 reference does, else what is wrong. Right kernels are 0.25 away from it on
    this sample (worked out by running the compiled code step by step), which is what 4-bit weights cost; tokens one place off give 0.5 or more."""
    q, k, v = _sample(device)
    out, words = run(q, k, v, 1.0, prefix=128)
    want = reference(q, k, v, words)
    off = float((out.float() - want).norm() / want.norm())
    share = float(count_kept(words)) / (words.shape[0] * words.shape[1] * -(-k.shape[1] // K_ROWS))
    if not off < 0.3:                          # also when it is not a number
        return f"its answers are {off:.0%} away from the reference{_first_wrong_step(device, run)}"
    if not 0.0 < share < 0.9:
        return f"it kept {share:.0%} of the blocks in a test where some must be skipped"
    return ""


def unavailable(device=None) -> str:
    """"" when Sol-Attn2 works on this card, else the reason. The first question about a card loads the kernels and tests them."""
    try:
        if not torch.cuda.is_available():
            return "there is no NVIDIA card"
        device = torch.device("cuda", torch.cuda.current_device()) if device is None or torch.device(device).type != "cuda" else torch.device(device)
        key = device.index if device.index is not None else torch.cuda.current_device()
        if key not in _verdicts:
            if torch.cuda.get_device_capability(device) != CARD:
                _verdicts[key] = "its kernels are made for the RTX PRO 6000 (Blackwell) and RTX 5090 only"
            else:
                _verdicts[key] = check(device)
        return _verdicts[key]
    except torch.OutOfMemoryError:
        return "the card has no memory left to test it"          # said again only if it is still so at the next run
    except Exception as exc:  # noqa: BLE001 -- a driver that refuses must not end the run
        log.warning("Sol-Attn2 does not work on this card", exc_info=True)
        return str(exc)
