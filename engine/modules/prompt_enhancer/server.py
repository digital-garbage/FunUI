"""The prompt enhancer on the server: at the prepare station the prompt is rewritten, and the model reads the result.

The language model is loaded for the rewrite and freed before the text encoder runs. Any failure keeps the original
prompt and says why in the job's log."""

import random
import time

from . import text as T

_DTYPES = {"bf16": "bfloat16", "fp16": "float16", "fp32": "float32"}


def _load(source, precision, device):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    dtype = getattr(torch, _DTYPES.get(precision, "bfloat16"))
    if device.type == "cpu" and dtype != torch.float32:
        dtype = torch.float32
    tok = AutoTokenizer.from_pretrained(source)
    try:
        model = AutoModelForCausalLM.from_pretrained(source, torch_dtype=dtype)
    except (ValueError, KeyError):                                  # a multimodal checkpoint: its text part is what writes
        from transformers import AutoModelForImageTextToText
        model = AutoModelForImageTextToText.from_pretrained(source, torch_dtype=dtype)
    return tok, model.to(device).eval()


def _ids(tok, system, user, thinking):
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    for kw in ({"enable_thinking": bool(thinking)}, {}):
        for msgs in (messages, [{"role": "user", "content": f"{system}\n\n{user}"}]):   # a template with no system turn gets it in the user turn
            try:
                out = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True, **kw)
                return out["input_ids"]
            except Exception:                                      # noqa: BLE001 -- the next form is tried
                continue
    return tok(f"{system}\n\n{user}", return_tensors="pt")["input_ids"]


def generate(tok, model, system, user, s):
    """-> raw text the model wrote."""
    import torch
    ids = _ids(tok, system, user, s.get("thinking")).to(model.device)
    sampling = not s.get("greedy") and float(s.get("temperature", 0.7)) > 0
    kw = dict(max_new_tokens=int(s.get("max_length", 400)), do_sample=sampling, repetition_penalty=float(s.get("repetition_penalty", 1.3)),
              no_repeat_ngram_size=5, pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
    if sampling:
        kw.update(temperature=max(float(s.get("temperature", 0.7)), 0.01), top_p=float(s.get("top_p", 0.92)), top_k=int(s.get("top_k", 50)))
    seed = int(s.get("seed") or 0) or random.randrange(1, 2 ** 31)
    torch.manual_seed(seed)
    with torch.no_grad():
        out = model.generate(ids, **kw)
    return tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)


def prepare(run) -> None:
    s = run.settings
    original = str(run.values.get("prompt") or "")
    if not original.strip():
        return
    source = str(s.get("model") or "").strip()
    if not source:
        run.note("no model is picked, so the prompt was used as typed")
        return
    body, marks = T.mask_markup(original)
    system = str(s.get("instructions") or "").strip() or T.STYLES.get(s.get("style"), T.SYSTEM_PROMPT)
    if marks:
        system += "\n\n" + T.MARKS_RULE
    started = time.time()
    tok = model = None
    try:
        import torch
        device = run.ctx.device
        tok, model = _load(source, s.get("precision", "bf16"), device)
        run.ctx.check_cancel()
        raw = generate(tok, model, system, body, s)
    except Exception as exc:                                        # noqa: BLE001 -- the prompt must still go through
        from backend.jobs import Cancelled
        if isinstance(exc, Cancelled):
            raise
        run.note(f"could not rewrite with {source}: {exc}; the prompt was used as typed")
        return
    finally:
        del model, tok
        try:
            import gc
            import torch
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:                                           # noqa: BLE001
            pass
    out, note, ok = T.finish(raw, original, marks, s.get("max_length"))
    if not ok:
        run.note(f"{note}")
        return
    run.values["prompt"] = out
    run.values["thinking"] = T.extract_thinking(raw)
    run.note(f"rewrote the prompt in {time.time() - started:.1f}s ({len(original)} -> {len(out)} characters){note}")
