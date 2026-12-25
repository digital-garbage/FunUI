"""What the ideas of a run are drawn from: phrases of earlier prompts and shortcuts, and what ratings said about them."""
from client.taste import IDEAS, IDEA_ROWS
from . import idea_votes, own_ideas, phrases

KIND = IDEAS
KEEP = IDEA_ROWS
REQUIRED_CAPTURE = "ideas_v2"
HISTORY_LIMIT = 2048


def shortlist(history, prompt, clips):
    """Keep recent pieces, then rotate older ones without discarding the local library."""
    if len(history) <= HISTORY_LIMIT:
        return history
    recent = HISTORY_LIMIT // 2
    older = history[:-recent]
    start = (int(own_ideas.digest(prompt), 16) + clips * recent) % len(older)
    return [older[(start + i) % len(older)] for i in range(HISTORY_LIMIT - recent)] + history[-recent:]


def candidates(history, said, prompt, clips, seed, full=False, groups=None):
    """One pass over shortcuts before seconds. Rotate overflowing groups across seeds."""
    from collections import deque
    if groups is None:
        groups, _ = own_ideas.shortcut_groups()
    if full:
        seen = {p for _, p in said}
        result = []
        for group in [history, *groups]:
            for kind, phrase in group:
                if phrase not in seen and len(phrase) <= own_ideas.MAX_CHARS:
                    seen.add(phrase)
                    result.append([kind, phrase])
        return result
    if not groups:
        return shortlist(history, prompt, clips)
    offset = int(own_ideas.digest(f"{prompt}/{seed}"), 16) + clips
    start = offset % len(groups)
    queue = deque()
    for group in groups[start:] + groups[:start]:
        pos = offset % len(group)
        queue.append(deque(group[pos:] + group[:pos]))
    seen = {p for _, p in said}
    selected = []
    def take(group, limit):
        while group and len(selected) < limit:
            kind, p = group.popleft()
            if p not in seen:
                seen.add(p)
                selected.append([kind, p])
                return

    # Leave room for rated history even with hundreds of shortcuts.
    limit = HISTORY_LIMIT - min(len(history), HISTORY_LIMIT // 8)
    for _ in range(len(queue)):
        group = queue.popleft()
        take(group, limit)
        if group:
            queue.append(group)
    past = deque(reversed(shortlist(history, prompt, clips)))
    while past and len(selected) < HISTORY_LIMIT:
        take(past, HISTORY_LIMIT)
    while queue and len(selected) < HISTORY_LIMIT:
        group = queue.popleft()
        take(group, HISTORY_LIMIT)
        if group:
            queue.append(group)
    # The reader starts from the end when it has to spread the work over runs.
    return selected[::-1]


def prepare(run):
    settings = getattr(run, "settings", None) or {}
    rows = run.taste.rows(KIND)
    from client.rating_context import matching
    from ..attention_steering.adherence import corrections
    local = matching(rows, run.prompt, run.cond)
    lost = corrections(local).get("words", [])
    ideas = idea_votes.collect(rows, local)
    # A prompt about to be rewritten gives no ideas: the text that replaces it does, and comes back with the clip.
    rewritten = getattr(run, "rewritten", False)
    others, said = own_ideas.learn(run.taste, "" if rewritten else run.prompt)
    offered, replacements = [], []
    full = bool(settings.get("full_dictionary"))
    if rewritten or not own_ideas.about_children(run.prompt):
        groups, replacements = own_ideas.shortcut_groups()
        offered = candidates(others, said, run.prompt, ideas.get("clips", 0), getattr(run, "seed", None), full, groups)
        if full:
            ideas["full_dictionary"] = True
    offered.extend(list(x) for x in said)
    if offered or rewritten:
        ideas["own"] = offered
        actions = {phrases.key(p) for k, p in offered if k == "action"}
        sentences = {phrases.key(p) for k, p in offered if k == "action" and p.endswith(".")}
        ideas["order"] = idea_votes.orders(rows, local, actions, own_ideas.order(run.taste), sentences)
        ideas["mixes"], ideas["around"] = idea_votes.mixes(rows, local), idea_votes.around(rows, offered)
        ideas["together"] = idea_votes.together(rows, own_ideas.scenes(run.taste),
                                                [] if own_ideas.about_children(run.prompt) else replacements, offered, full)
        ideas["wanted"] = idea_votes.wanted(local)
        ideas["typed"] = "" if rewritten else own_ideas.digest(run.prompt)
    lacking = own_ideas.missing(local, lost, run.prompt, own_ideas.cut(run.prompt))
    if lacking:
        ideas["missing"] = lacking
    run.note(f"{len(rows)} rated clips, {len(local)} matching")
    return {**({"ideas": ideas} if ideas else {}), **({"words": lost} if lost else {})}, {"said_v1": own_ideas.numbers(said)}


def finished(store, rows):
    """What a finished clip brought back, before it is kept for its rating. A prompt rewritten on the backend, and each later one of a
    streamed clip, arrive as text: their pieces are kept with
    those of the typed ones, and the text itself is not stored."""
    rows = dict(rows)
    text = rows.pop("prompt_text", None)
    actual = bytes(text.tolist()).decode("utf-8", "ignore") if text is not None else ""
    if rows.pop("timed_opening", None) is not None:
        from client.rating_context import signature
        rows.pop("said_v1", None)
        rows["terms_v1"] = signature(actual)
    if actual:
        _, said = own_ideas.learn(store, actual)
        typed = rows.get("said_v1")
        if said:
            rows["said_v1"] = own_ideas.numbers(said, () if typed is None else [int(k) for k in typed.ravel() if k])
    return rows
