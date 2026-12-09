"""Phrase probe: where does the model read a weighted phrase, and where does it matter?

Ported from v5. MEASUREMENT ONLY: nothing about a generation changes. Off by default (research data, and the response map costs one
extra model pass per phrase per call). The phrases are the ones Prompt markup placed (weighted `(word:1.5)`). Two maps per phrase, one
number per block: read[b] is the share of attention the picture tokens spend on the phrase's tokens at block b (a strided sample of
picture queries, averaged over steps; free); response[b] is how far block b's picture-row output moves when the phrase is masked from
every picture query (cumulative; one extra full pass per phrase per call). Anonymous by construction: phrases are numbered in prompt
order and only their token count is kept, never the text. Needs Prompt markup and a weighted phrase in the prompt.
"""

CONTRACT = 2
ID = "phrase_probe"
TITLE = "Phrase probe"
SIDE = "both"
STATION = "sample"
MOUNT = "generation.sampling"
CATEGORY = "system"
STATUS = "experimental"
REQUIRES = ["block_rows"]
HOOKS = ["model_call", "attention", "block"]
SWITCH = "enabled"

SETTINGS = {
    "enabled": {"type": "bool", "default": False, "label": "Phrase probe",
                "hint": "Measures where the model reads each weighted phrase and where it matters (research data; one extra model pass per phrase per model call). Needs Prompt markup on and a (word:1.5) in the prompt."},
}
