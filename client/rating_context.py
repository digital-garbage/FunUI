"""Local retrieval for rated trials. No encoder pass for a new prompt."""
from core.terms import signature


def matching(rows, text, cond):
    """Prefer compatible history. Use lexical overlap only without both embeddings."""
    from engine.modules.attention_bandit.learn import SAME, similarity

    current = set(signature(text)) - {0} if text else set()
    matches = []
    for row in rows:
        data = row["rows"]
        sim = similarity(cond, data.get("cond"))
        if sim is not None:
            if sim >= SAME:
                matches.append(row)
        elif current and "terms_v1" in data:
            other = set(data["terms_v1"].ravel()) - {0}
            if len(current & other) >= .6 * len(current | other):
                matches.append(row)
    return matches
