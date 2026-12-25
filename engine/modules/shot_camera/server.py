"""Movement infusion on the backend: rewrites the [Shot N] blocks of the prompt before it is encoded."""

import logging

from . import engine, memory

log = logging.getLogger(__name__)
CAMERA_SWITCHES = ("camera_moves", "shot_cuts", "cut_same_shot", "reframe_same_shot", "shot_views", "detail_notes")


def rewrites(values: dict, text: str) -> bool:
    return bool(any(values.get(k) for k in CAMERA_SWITCHES) and (text or "").strip())


def rewrite(text: str, values: dict, seconds=None, pieces=(), project: str = ""):
    """-> (new text, what happened, what the run chose for the rating that follows)."""
    seed = f"{engine.content_fingerprint(text)}:{values.get('variation', 0)}"
    said, arms, views = [], [], []
    infuse = memory.infuse_chance(float(values.get("focus_infusion_chance", 0.0)))
    bank = memory.infusion_bank(project) if infuse > 0 else []
    splitting = bool(values.get("cut_same_shot"))
    pieces = list(pieces)
    if (values.get("shot_cuts") or splitting) and engine.SHOT.search(text or ""):
        chance = memory.split_chance(float(values.get("shot_cuts_chance", 0.5))) if splitting else 0.0
        text, info = engine.add_shot_cuts(text, seconds, seed=seed, chance=chance, pieces=pieces,
                                          transition=float(values.get("cut_difference_chance", 0.0)),
                                          uneven=memory.length_chance(float(values.get("uneven_shots_chance", 0.0))))
        arms += info.get("arms", [])
        said.append(f"cuts at {', '.join(info['times'])}" + (f" ({info['before']}→{info['after']} shots)" if info["after"] != info["before"] else "") if info["times"] else f"cuts: {info['why'] or 'none'}")
        if info.get("transitions"):
            said[-1] += f" · transitions: {', '.join(info['transitions'])}"
    if values.get("reframe_same_shot") and engine.SHOT.search(text or ""):
        text, info = engine.add_reframes(text, seed=seed, chance=memory.reframe_chance(float(values.get("reframe_chance", 0.5))),
                                         pieces=pieces, stats=memory.view_stats(), arms=memory.arm_stats(), infuse=infuse, bank=bank)
        arms += info["arms"]
        views += [{"view": a["view"], "traits": a["traits"]} for a in info["added"] if a["view"]]
        said.append("reframes: " + (", ".join(f"shot {a['shot']} " + (f"to {a['target']}" if a["target"] else "moves") + (f" ({a['view']})" if a["view"] else "") for a in info["added"])
                                    if info["added"] else "none" + ("" if info["arms"] else " (no shortcut boundary inside a shot)")))
    if values.get("shot_views") and engine.SHOT.search(text or ""):
        skipped = []
        text, added = engine.add_shot_views(text, seed=seed, chance=float(values.get("shot_views_chance", 0.4)), stats=memory.view_stats(), skipped=skipped)
        views += [{"view": a["view"], "traits": a["traits"]} for a in added]
        said.append("views: " + (", ".join(f"shot {a['shot']} {a['view']}" for a in added) if added else f"none ({'; '.join(skipped) or 'nothing to do'})"))
    if values.get("camera_moves") and engine.SHOT.search(text or ""):
        chance = memory.effective_chance(float(values.get("camera_moves_chance", 0.7)))
        before = text
        text, report = engine.add_camera_moves(text, seed=seed, chance=chance, prior=memory.prior(), arms=memory.arm_stats(), infuse=infuse, bank=bank)
        arms += [a for r in report for a in r.get("arms", [])]
        if report:
            memory.observe(engine.content_fingerprint(before), [w for r in report for w in r.get("lemmas", [])], project)
        moved = [r for r in report if r["move"]]
        said.append(f"moves: {len(moved)} of {len(report)} shots" + ("" if moved else " (" + "; ".join(f"shot {r['shot']} {r['why']}" for r in report) + ")")
                    + (" · infused: " + ", ".join(r["infused"] for r in report if r.get("infused")) if any(r.get("infused") for r in report) else ""))
    details = []
    if values.get("detail_notes") and engine.SHOT.search(text or ""):
        base = float(values.get("detail_notes_chance", 0.5))
        rows = []
        for row in memory.detail_bank():
            row = dict(row)
            row["chance"] = memory.detail_chance(base, row["good"], row["bad"])
            rows.append(row)
        text, info = engine.add_detail_notes(text, seed=seed, chance=base, bank=rows)
        details = info.get("added") or []
        said.append("details: " + (", ".join(f"shot {d['shot']} {d['phrase']}" for d in details) if details else info.get("why") or "none"))
    return text, "; ".join(said), {"views": views, "arms": arms, "details": details, "text": text if values.get("detail_notes") else None}


def prepare(run) -> None:
    text = str(run.values.get("prompt") or "")
    values = run.settings
    if not rewrites(values, text):
        reason = ("no camera options enabled" if not any(values.get(k) for k in CAMERA_SWITCHES)
                  else "empty prompt")
        run.note(f"Camera skipped, {reason}")
        return
    # A plain prompt is a single shot. Keep the synthetic marker out of
    # untouched prompts, including misses from the probability draws.
    implicit = not engine.SHOT.search(text)
    source = "[Shot 1] " + text if implicit else text
    learned = run.learned or {}
    pieces = learned.get("pieces") or []
    job = getattr(run.ctx, "job_id", None)
    # The memory belongs to the person's computer: this run works on the copy it was sent with and hands back what it changed.
    with memory.using(learned.get("memory") or {}) as journal, engine.tagger_report() as status:
        try:
            out, said, chose = rewrite(source, values, run.values.get("seconds"), pieces, str(values.get("project") or ""))
        except Exception as exc:                                 # noqa: BLE001 -- a rewrite is never worth the run
            run.note(f"Camera skipped, rewrite failed ({type(exc).__name__}), {status['tagger']}")
            run.note(f"left the prompt as written ({type(exc).__name__}: {exc})")
            return
        if implicit and out == source:
            out = text
            if chose["text"] is not None:
                chose["text"] = text
        run.values["prompt"] = out
        mode = "single implicit shot" if implicit else "explicit shot markers"
        # Detailed notes can contain prompt fragments. Keep the normal line
        # limited to the outcome and counts, even when focus infusion ran.
        if out != text:
            import hashlib
            choices = ([v["view"] for v in chose["views"]],
                       [a for a in chose["arms"] if not a.startswith(("word:", "infused:"))])
            run.values["camera_key"] = int.from_bytes(hashlib.blake2b(
                repr(choices).encode(), digest_size=7).digest(), "big")
            count = len(engine.SHOT.findall(out))
            run.note(f"Camera applied, {mode} (shots={count}, views={len(chose['views'])}, "
                     f"automatic moves={chose['arms'].count('move:yes')}), {status['tagger']}")
        else:
            run.note(f"Camera unchanged, {mode}, no eligible edit selected, {status['tagger']}")
        run.note(said)
        if job and (chose["views"] or chose["arms"] or chose.get("text") is not None):
            try:
                memory.record_run(job, chose)
            except Exception as exc:                             # noqa: BLE001 -- only the learning is lost
                log.warning("Movement infusion could not remember this run: %s", exc)
    if journal:
        import json
        import torch
        run.capture("journal", torch.frombuffer(bytearray(json.dumps(journal).encode("utf-8")), dtype=torch.uint8))


def routes():
    return "conditioning_shot_camera", []          # the memory, its forgetting and its ratings are answered on the person's computer (client/shot_routes.py)
