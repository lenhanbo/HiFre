import pytest
import torch
from munch import Munch
from torch import nn
from types import SimpleNamespace

from higan_frequency.losses import (optional_supcon_loss,
                                    supervised_contrastive_loss,
                                    supcon_weight_at_step)
from networks.model import AdversarialModel


def test_supcon_is_finite_and_backpropagates():
    features = torch.tensor(
        [[1.0, 0.0], [0.9, 0.1], [-1.0, 0.0], [-0.9, 0.1]],
        requires_grad=True)
    writers = torch.tensor([0, 0, 1, 1])
    loss = supervised_contrastive_loss(features, writers)
    loss.backward()
    assert torch.isfinite(loss)
    assert features.grad is not None and features.grad.abs().sum() > 0


def test_generated_supcon_reaches_generator_and_encoder():
    encoder = nn.Linear(5, 3)
    generator = nn.Linear(5, 5)
    references = torch.randn(4, 5)
    writers = torch.tensor([0, 0, 1, 1])
    style = encoder(references)
    generated = generator(torch.cat((torch.zeros(4, 2), style), dim=1))
    generated_style = encoder(generated)
    supervised_contrastive_loss(generated_style, writers).backward()
    assert encoder.weight.grad is not None and encoder.weight.grad.abs().sum() > 0
    assert generator.weight.grad is not None and generator.weight.grad.abs().sum() > 0


def test_model_supcon_branch_uses_shared_noise_and_reaches_g_and_e():
    class Encoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.projection = nn.Linear(1, 96)

        def forward(self, images, lengths, backbone=None, vae_mode=False):
            pooled = images.mean((1, 2, 3), keepdim=False).unsqueeze(1)
            return self.projection(pooled)

    class Generator(nn.Module):
        def __init__(self):
            super().__init__()
            self.projection = nn.Linear(128, 32 * 32)

        def forward(self, latent, labels, label_lens):
            return self.projection(latent).reshape(len(latent), 1, 32, 32)

    model = object.__new__(AdversarialModel)
    model.device = torch.device("cpu")
    model.opt = SimpleNamespace(char_width=16)
    model.supcon_text_mode = "per_item"
    model.supcon_temperature = 0.07
    model.models = Munch(
        G=Generator(), E=Encoder(), W=SimpleNamespace(cnn_backbone=None))
    images = torch.randn(4, 1, 32, 32)
    writers = torch.tensor([0, 0, 1, 1])
    labels = torch.tensor([[1, 2], [3, 4], [5, 6], [7, 8]])
    loss = model._supcon_loss(
        images, torch.full((4,), 32), writers, labels, torch.full((4,), 2))
    loss.backward()
    assert model.models.G.projection.weight.grad is not None
    assert model.models.G.projection.weight.grad.abs().sum() > 0
    assert model.models.E.projection.weight.grad is not None
    assert model.models.E.projection.weight.grad.abs().sum() > 0


def test_disabled_supcon_does_not_construct_auxiliary_graph():
    called = False

    def forbidden():
        nonlocal called
        called = True
        raise AssertionError("disabled SupCon must not call its generated-style branch")

    result = optional_supcon_loss(0.0, torch.tensor(1.0), forbidden)
    assert result.item() == 0.0
    assert not called


def test_supcon_step_schedule():
    assert supcon_weight_at_step(99, 0.1, 100, 10) == 0.0
    assert supcon_weight_at_step(100, 0.1, 100, 10) == pytest.approx(0.01)
    assert supcon_weight_at_step(109, 0.1, 100, 10) == pytest.approx(0.1)
    assert supcon_weight_at_step(500, 0.1, 100, 0) == pytest.approx(0.1)
