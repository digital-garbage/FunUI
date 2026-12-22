import weakref

import torch

from backend.runner import ModelCache, let_go


class Holder:
    pass


def test_a_failed_runs_locals_are_freed_when_the_error_is_let_go():
    seen = []

    def run():
        big = Holder()                       # stands for a latent or an activation of the run
        seen.append(weakref.ref(big))
        raise torch.OutOfMemoryError("CUDA out of memory")

    try:
        run()
    except torch.OutOfMemoryError as exc:
        assert seen[0]() is not None         # the error keeps the frame, and the frame keeps it
        let_go(exc)
        assert seen[0]() is None
        assert "out of memory" in str(exc)


def test_a_new_model_pushes_the_old_one_out_before_it_loads():
    from backend.runner import ModelCache

    class Mem:
        def __init__(self):
            self.log = []

        def register(self, name, module, stream="", working_bytes=0):
            self.log.append(("register", name))

        def discard(self, name):
            self.log.append(("discard", name))

        def forget(self, name):
            self.log.append(("forget", name))

    mem = Mem()
    cache = ModelCache(mem, limit=1)
    assert cache.get("a") is None
    cache.add("a", object(), {"text": torch.nn.Linear(1, 1)})
    assert cache.get("a") is not None
    assert cache.get("b") is None                       # a miss: "a" is already gone, before "b" is built
    assert [e for e in mem.log if e[0] == "discard"] and not cache.items


def test_an_extra_part_no_run_asked_for_is_not_kept():
    from backend.runner import ModelCache

    class Mem:
        def register(self, *a, **k):
            pass

        def discard(self, name):
            pass

    cache = ModelCache(Mem(), limit=3)
    cache.begin()
    cache.add("upscaler", object(), {"net": torch.nn.Linear(1, 1)})
    cache.add("vae", object(), {"net": torch.nn.Linear(1, 1)})
    cache.trim()
    assert set(cache.items) == {"upscaler", "vae"}      # both were asked for in the run that loaded them
    cache.begin()
    assert cache.get("vae") is not None                 # the next run asks for the VAE only
    cache.trim()
    assert set(cache.items) == {"vae"}


def test_a_part_of_a_module_this_request_does_not_use_goes_at_its_start():
    from backend.runner import ModelCache

    class Mem:
        def register(self, *a, **k):
            pass

        def discard(self, name):
            pass

    cache = ModelCache(Mem(), limit=4)
    cache.add(("two_stage", "upscaler", "x"), object(), {"net": torch.nn.Linear(1, 1)})
    cache.add(("h3", "decode_vae", "y"), object(), {"net": torch.nn.Linear(1, 1)})
    cache.keep_only_for({"decode_vae"}, {"two_stage", "decode_vae", "corrector"})
    assert set(cache.items) == {("h3", "decode_vae", "y")}


def test_a_full_card_does_not_turn_a_fast_kernel_off_for_good():
    from backend import quant
    quant._BROKEN.discard("int8_swiglu")
    quant._turn_off("int8_swiglu", "OutOfMemoryError: CUDA out of memory. Tried to allocate 462.00 MiB")
    assert "int8_swiglu" not in quant._BROKEN
    quant._turn_off("int8_swiglu", "RuntimeError: no kernel for this card")
    assert "int8_swiglu" in quant._BROKEN
    quant._BROKEN.discard("int8_swiglu")


def test_a_module_that_is_not_asked_for_lets_go_of_the_files_it_kept():
    from engine.modules.few_step import server as few_step
    from engine.modules.few_step.ptd import server as ptd
    from engine.modules.streaming import server as streaming
    ptd._kept.update(stamp=1, adapter=object())
    streaming._kept.update(stamp=1, adapter=object())
    few_step.release()
    streaming.release()
    assert not ptd._kept and not streaming._kept


def test_parts_of_the_running_job_never_push_each_other_out():
    class Mem:
        parts = {}
        def register(self, *a, **k): pass
        def discard(self, *a): pass
        def forget(self, *a): pass
    cache = ModelCache(Mem(), limit=2)
    cache.add("old", object(), {})
    cache.begin()
    for key in ("a", "b", "c"):
        assert cache.get(key) is None
        cache.add(key, object(), {})
    assert set(cache.items) == {"a", "b", "c"}, "the job needs all three, and the one it does not need is gone"
    cache.trim()
    cache.add("later", object(), {})
    assert len(cache.items) <= 2
