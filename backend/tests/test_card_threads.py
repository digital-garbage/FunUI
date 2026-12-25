"""Kernel library calls go to a thread whose library state belongs to their card (comfy-kitchen keeps one cuBLASLt handle per thread)."""

import threading

import torch

from backend import card_threads


def test_a_thread_keeps_its_first_card_and_hands_other_cards_to_their_own_thread(monkeypatch):
    monkeypatch.setattr(card_threads, "_card_of", lambda args, kwargs: args[0])
    monkeypatch.setattr(card_threads, "_HOMES", {})
    monkeypatch.setattr(card_threads, "_LAUNCHERS", {})
    seen = []

    def kernel(card, value):
        seen.append((card, threading.get_ident()))
        return value * 2

    call = card_threads.on_its_card(kernel)
    me = threading.get_ident()
    assert call(0, 3) == 6 and call(1, 4) == 8 and call(0, 5) == 10 and call(1, 6) == 12
    by_card = {}
    for card, ident in seen:
        by_card.setdefault(card, set()).add(ident)
    assert by_card[0] == {me}                                       # the first card stays on the calling thread
    assert len(by_card[1]) == 1 and me not in by_card[1]            # the other card always on one other thread
    other = next(iter(by_card[1]))
    assert card_threads._HOMES[other] == 1


def test_errors_and_modes_come_back_to_the_caller(monkeypatch):
    monkeypatch.setattr(card_threads, "_card_of", lambda args, kwargs: args[0])
    monkeypatch.setattr(card_threads, "_HOMES", {})
    monkeypatch.setattr(card_threads, "_LAUNCHERS", {})

    def kernel(card):
        if card == 2:
            raise ValueError("bad card")
        return torch.is_inference_mode_enabled()

    call = card_threads.on_its_card(kernel)
    call(0)
    with torch.inference_mode():
        assert call(1) is True
    assert call(1) is False
    try:
        call(2)
    except ValueError as exc:
        assert "bad card" in str(exc)
    else:
        raise AssertionError("the error was lost")


def test_routed_module_wraps_functions_only():
    class Mod:
        size = 4

        @staticmethod
        def twice(x):
            return x * 2

    routed = card_threads.Routed(Mod)
    assert routed.size == 4 and routed.twice(torch.ones(1)).item() == 2.0
    assert hasattr(routed, "twice") and not hasattr(routed, "missing")
