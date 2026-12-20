

def test_a_diffusion_model_key_is_not_an_unsupported_adapter_mark():
    from engine.modules.lora.keys import _marked
    assert not _marked("model.diffusion_model.blocks.0.attn.weight", ".diff")
    assert _marked("blocks.0.attn.diff", ".diff")
    assert _marked("blocks.0.attn.diff.weight", ".diff")
    assert not _marked("blocks.0.attn.diff_b", ".diff")
