from backend.training.runbook import MAX_KEPT_LOSSES, RunBook, thin


def test_a_run_record_is_kept_and_thinned(tmp_path):
    book = RunBook(tmp_path)
    book.begin("one", "lora", 3, {"rank": 4})
    for v in (3.0, 2.0, 1.0):
        book.step(v)
    assert book.snapshot(1)["loss"] == [2.0, 1.0]
    book.finish("done", lora="lora.safetensors")
    runs = book.history()
    assert runs[0]["state"] == "done" and runs[0]["final_loss"] == 1.0
    assert book.record(runs[0]["run"])["loss"] == [3.0, 2.0, 1.0]
    assert book.forget(runs[0]["run"]) and book.history() == []
    assert len(thin(list(range(100000)))) == MAX_KEPT_LOSSES
    assert book.request_stop() is False
