from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from higan_frequency.band_encoders import (BandFeatureFusion,
                                           HighFrequencyDirectionalEncoder,
                                           LowFrequencyGlyphEncoder)
from networks.module import StyleEncoder


FREQUENCY_ENCODER_VARIANT = "single_gate_band_fusion_v5"


def _pad_right(image: torch.Tensor, width: int, mode: str) -> torch.Tensor:
    amount = width - image.shape[-1]
    if amount <= 0:
        return image
    while amount:
        if image.shape[-1] <= 1:
            return F.pad(image, (0, amount), mode="replicate")
        step = min(amount, image.shape[-1] - 1)
        image = F.pad(image, (0, step), mode=mode)
        amount -= step
    return image


class LearnedFrequencyGate(nn.Module):
    """Create the pipeline's single learned low/high softmax partition."""

    def __init__(self):
        super().__init__()
        self.coordinate_weight = nn.Parameter(torch.zeros(2, 4))
        self.magnitude_weight = nn.Parameter(torch.zeros(2))
        self.bias = nn.Parameter(torch.zeros(2))
        with torch.no_grad():
            self.coordinate_weight[0, 2] = -4.0
            self.coordinate_weight[1, 2] = 4.0
            self.bias.copy_(torch.tensor([1.0, -1.0]))

    def forward(self, value: torch.Tensor):
        source = value.float()
        spectrum = torch.fft.fft2(source, dim=(-2, -1))
        height, width = source.shape[-2:]
        fy = torch.fft.fftfreq(height, device=source.device, dtype=source.dtype)
        fx = torch.fft.fftfreq(width, device=source.device, dtype=source.dtype)
        abs_y = fy.abs()[:, None].expand(height, width)
        abs_x = fx.abs()[None, :].expand(height, width)
        radius = torch.sqrt(abs_x.square() + abs_y.square() + 1e-12)
        coordinates = torch.stack((abs_x, abs_y, radius, abs_x - abs_y), dim=0)
        magnitude = torch.log1p(spectrum.abs()).mean(dim=1)
        magnitude = (magnitude - magnitude.mean((-2, -1), keepdim=True)) / (
            magnitude.std((-2, -1), keepdim=True) + 1e-6)
        coordinate_logits = torch.einsum(
            "kc,chw->khw", self.coordinate_weight, coordinates)
        logits = (coordinate_logits[None, ...]
                  + magnitude[:, None, ...] * self.magnitude_weight[None, :, None, None]
                  + self.bias[None, :, None, None])
        masks = torch.softmax(logits, dim=1)
        branch_spectra = spectrum[:, None, ...] * masks[:, :, None, ...]
        branch_values = torch.fft.ifft2(branch_spectra, dim=(-2, -1)).real
        return branch_values[:, 0], branch_values[:, 1], masks


class LearnedFrequencyBandSplitter(nn.Module):
    """Learn complementary low/high masks directly from the original FFT."""

    def __init__(self, padding_mode: str = "reflect"):
        super().__init__()
        if padding_mode != "reflect":
            raise ValueError("frequency.padding_mode must be 'reflect'")
        self.padding_mode = str(padding_mode)
        self.gate = LearnedFrequencyGate()

    def forward(self, images: torch.Tensor, image_lens: torch.Tensor,
                return_masks: bool = False):
        if images.ndim != 4:
            raise ValueError("images must have shape [batch, channels, height, width]")
        if len(image_lens) != len(images):
            raise ValueError("image_lens must contain one width per image")
        source = images.float()
        canvas_width = source.shape[-1]
        widths = [int(width) for width in image_lens.detach().cpu().tolist()]
        groups: dict[int, list[int]] = {}
        for index, width in enumerate(widths):
            if width < 1 or width > canvas_width:
                raise ValueError(f"invalid image width {width} for canvas {canvas_width}")
            groups.setdefault(width, []).append(index)

        lows: list[torch.Tensor | None] = [None] * len(source)
        highs: list[torch.Tensor | None] = [None] * len(source)
        sample_masks: list[torch.Tensor | None] = [None] * len(source)
        for width, indices in groups.items():
            batch_indices = torch.as_tensor(indices, device=source.device, dtype=torch.long)
            valid = source.index_select(0, batch_indices)[..., :width]
            low_group, high_group, masks = self.gate(valid)
            for group_index, source_index in enumerate(indices):
                lows[source_index] = _pad_right(
                    low_group[group_index], canvas_width, self.padding_mode)
                highs[source_index] = _pad_right(
                    high_group[group_index], canvas_width, self.padding_mode)
                sample_masks[source_index] = masks[group_index]
        result = (torch.stack(lows), torch.stack(highs))  # type: ignore[arg-type]
        return result + (sample_masks,) if return_masks else result


class FrequencyStyleEncoder(nn.Module):
    """Band-specific low/pixel/high encoders with a HiGAN pixel-style anchor."""

    def __init__(self, padding_mode: str = "reflect", band_config=None, **encoder_kwargs):
        super().__init__()
        if int(encoder_kwargs.get("style_dim", 32)) != 32:
            raise ValueError("FrequencyStyleEncoder requires EncModel.style_dim=32")
        self.padding_mode = str(padding_mode)
        self.band_splitter = LearnedFrequencyBandSplitter(self.padding_mode)
        self.pixel_encoder = StyleEncoder(**encoder_kwargs)
        settings = dict(band_config or {})
        common = {
            "style_dim": 32,
            "base_channels": int(settings.get("base_channels", 32)),
            "max_channels": int(settings.get("max_channels", 128)),
            "norm_groups": int(settings.get("norm_groups", 8)),
            "init": str(settings.get("init", "N02")),
        }
        self.low_encoder = LowFrequencyGlyphEncoder(
            kernel_sizes=tuple(settings.get("low_kernel_sizes", (3, 5))),
            dilation=int(settings.get("low_dilation", 2)), **common)
        self.high_encoder = HighFrequencyDirectionalEncoder(
            directional_lengths=tuple(
                settings.get("high_directional_lengths", (3, 5, 7))), **common)
        self.fusion = BandFeatureFusion(
            style_dim=32,
            num_heads=int(settings.get("fusion_heads", 4)),
            hidden_dim=int(settings.get("fusion_hidden_dim", 192)),
            dropout=float(settings.get("fusion_dropout", 0.0)),
        )

    @property
    def style_dim(self) -> int:
        return self.pixel_encoder.style_dim * 3

    def encode_pixel(self, images: torch.Tensor, image_lens: torch.Tensor,
                     wid_cnn_backbone=None, vae_mode: bool = False):
        """Run the unchanged HiGAN StyleEncoder on the original pixel image."""
        return self.pixel_encoder(
            images.float(), image_lens, wid_cnn_backbone, vae_mode=vae_mode)

    def forward(self, images: torch.Tensor, image_lens: torch.Tensor,
                wid_cnn_backbone=None, vae_mode: bool = False):
        low, high = self.band_splitter(images, image_lens)
        low_style = self.low_encoder(low, image_lens)
        high_style = self.high_encoder(high, image_lens)
        if not vae_mode:
            pixel_style = self.encode_pixel(
                images, image_lens, wid_cnn_backbone, vae_mode=False)
            return self.fusion(low_style, pixel_style, high_style)
        pixel_z, pixel_mu, pixel_logvar = self.encode_pixel(
            images, image_lens, wid_cnn_backbone, vae_mode=True)
        fused_style = self.fusion(low_style, pixel_z, high_style)
        return fused_style, pixel_mu, pixel_logvar
