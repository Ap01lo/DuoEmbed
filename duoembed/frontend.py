"""Checkpoint-compatible 16 kHz frontends. Both return [batch, time, mel]."""
import math

import torch
from torch import nn
from torch.nn import functional as F


def _filters(frequencies, mel):
    edges = 700 * (10 ** (mel / 2595) - 1)
    hz = frequencies[:, None]
    rise = (hz - edges[:-2]) / (edges[1:-1] - edges[:-2])
    fall = (edges[2:] - hz) / (edges[2:] - edges[1:-1])
    return torch.minimum(rise, fall).clamp_min(0)


def window_cmn(features):
    return features - features.mean(-2, keepdim=True)


class EarsCausalLogMel(nn.Module):
    def __init__(self):
        super().__init__()
        endpoints = 2595 * torch.log10(1 + torch.tensor([20., 7600.]) / 700)
        filters = _filters(torch.fft.rfftfreq(512, 1 / 16000), torch.linspace(*endpoints, 82))
        self.register_buffer('window', torch.hann_window(400), persistent=False)
        self.register_buffer('mel_filters', filters, persistent=False)

    def forward(self, waveform):
        with torch.autocast(waveform.device.type, enabled=False):
            frames = F.pad(waveform.float(), (240, 0)).unfold(-1, 400, 160)
            power = torch.fft.rfft(frames * self.window, n=512).abs().square()
            return (power @ self.mel_filters).clamp_min(1e-7).log()


class CausalLogMel(nn.Module):
    def __init__(self):
        super().__init__()
        low, high = (2595 * math.log10(1 + f / 700) for f in (20, 7800))
        bank = _filters(torch.linspace(0, 8000, 201), torch.linspace(low, high, 82)).T.contiguous()
        bank = bank / bank.sum(dim=1, keepdim=True).clamp_min(1e-8)
        self.register_buffer('window', torch.hann_window(400))
        self.register_buffer('mel_bank', bank)

    def forward(self, waveform):
        with torch.autocast(waveform.device.type, enabled=False):
            spec = torch.stft(F.pad(waveform.float(), (240, 0)), n_fft=400, hop_length=160,
                              window=self.window, center=False, return_complex=True)
            power = spec.abs().square().transpose(1, 2)
            return (power @ self.mel_bank.T).clamp_min(1e-6).log()
