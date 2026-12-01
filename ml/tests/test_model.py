"""Masking, fixed sequence length, and runtime-sized initial state."""

import torch

from ml.model import HistoryPredictor


def test_invalid_channels_are_masked_after_projection():
    torch.manual_seed(0)
    model = HistoryPredictor().eval()
    history = torch.zeros(2, 11, 7)
    history[:, -4:, 6] = 1.0
    history[:, -4:, 4] = 1.0
    history[:, -4:, 0] = torch.linspace(-1.2, 0.0, 4)
    mutated = history.clone()
    mutated[:, :-4, :6] = 9.0
    with torch.no_grad():
        base, _ = model(history)
        other, _ = model(mutated)
    assert torch.allclose(base, other)


def test_gru_consumes_the_full_eleven_steps():
    seen = []

    def hook(_module, inputs, _output):
        seen.append(tuple(inputs[0].shape))

    model = HistoryPredictor().eval()
    handle = model.gru.register_forward_hook(hook)
    try:
        history = torch.zeros(3, 11, 7)
        history[..., 6] = 1.0
        model(history)
    finally:
        handle.remove()
    assert seen == [(3, 11, 64)]


def test_initial_state_follows_runtime_batch():
    model = HistoryPredictor().eval()
    with torch.no_grad():
        one, logits_one = model(torch.zeros(1, 11, 7))
        many, logits_many = model(torch.zeros(5, 11, 7))
    assert one.shape == (1, 3, 30, 2)
    assert many.shape == (5, 3, 30, 2)
    assert logits_one.shape == (1, 3)
    assert logits_many.shape == (5, 3)
