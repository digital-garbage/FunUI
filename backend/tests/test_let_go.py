import weakref

import torch

from backend.runner import let_go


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
