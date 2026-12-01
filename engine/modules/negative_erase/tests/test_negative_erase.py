import torch

from backend.hooks import RunHooks
from backend.modules import ModuleRun
from engine.modules.negative_erase import server


def test_projection_removes_the_negative_direction_and_keeps_the_size():
    torch.manual_seed(0)
    neg = torch.randn(1, 5, 16)
    tags = torch.ones(5, dtype=torch.long)
    unit = server.direction(neg, tags)
    emb = torch.randn(1, 5, 16)
    out = server.erase(emb, tags, unit, 1.0, "project", renorm=False)
    assert torch.allclose(out[0] @ unit, torch.zeros(5), atol=1e-5)
    kept = server.erase(emb, tags, unit, 1.0, "project", renorm=True)
    assert torch.allclose(kept.norm(dim=-1), emb.norm(dim=-1), atol=1e-4)
    assert torch.equal(server.erase(emb, tags, unit, 0.0), emb)


def test_only_text_rows_change():
    tags = torch.tensor([1, 0, 1, 0])
    neg = torch.randn(1, 4, 8)
    unit = server.direction(neg, tags)
    emb = torch.randn(1, 4, 8)
    out = server.erase(emb, tags, unit, 1.0, "subtract")
    assert torch.equal(out[0, 1], emb[0, 1]) and torch.equal(out[0, 3], emb[0, 3]) and not torch.equal(out[0, 0], emb[0, 0])


def test_the_module_adds_a_text_edit_only_with_a_negative():
    tags = torch.ones(5, dtype=torch.long)
    hooks = RunHooks()
    run = ModuleRun("negative_erase", {"strength": 1.0}, hooks, None,
                    values={"negative": lambda: (torch.randn(1, 5, 16), tags), "text_tags": tags})
    server.sample(run)
    assert len(hooks.text_edits) == 1
    hooks2 = RunHooks()
    run2 = ModuleRun("negative_erase", {"strength": 1.0}, hooks2, None, values={"negative": lambda: None, "text_tags": tags})
    server.sample(run2)
    assert hooks2.text_edits == [] and "no negative" in run2.notes[-1]
