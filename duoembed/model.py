"""Window-causal dual-slot speaker embedding extractor."""
from __future__ import annotations

from copy import deepcopy
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from .frontend import CausalLogMel, EarsCausalLogMel, window_cmn


class Output(NamedTuple):
    embeddings: torch.Tensor
    frame_activity_logits: torch.Tensor
    mel_hat: torch.Tensor | None


class Residual2D(nn.Module):
    def __init__(self, incoming, width, stride):
        super().__init__()
        self.conv = nn.Conv2d(incoming, width, 3, stride=(stride, 1), padding=(1, 0))
        self.refine = nn.Conv2d(width, width, 3, padding=(1, 0))
        self.norm = nn.LayerNorm(width)
        self.skip = nn.Conv2d(incoming, width, 1, stride=(stride, 1))

    def forward(self, x):
        y = F.gelu(self.conv(F.pad(x, (2, 0))))
        y = self.refine(F.pad(y, (2, 0))) + self.skip(x)
        return F.gelu(self.norm(y.permute(0, 2, 3, 1))).permute(0, 3, 1, 2)


class AxialAttention(nn.Module):
    def __init__(self, width, heads, causal):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.proj = nn.Linear(width, width)
        self.heads = heads
        self.causal = causal

    def forward(self, x):
        batch, bands, length, channels = x.shape
        qkv = self.qkv(self.norm(x)).reshape(batch * bands, length, 3, self.heads, channels // self.heads)
        query, key, value = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        y = F.scaled_dot_product_attention(query, key, value, is_causal=self.causal)
        return x + self.proj(y.transpose(1, 2).reshape_as(x))


class TFConformer(nn.Module):
    def __init__(self, width):
        super().__init__()
        def feed_forward():
            return nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 3 * width), nn.SiLU(),
                                 nn.Linear(3 * width, width))
        self.pre = feed_forward()
        self.post = feed_forward()
        self.frequency = AxialAttention(width, 5, False)
        self.time = AxialAttention(width, 5, True)
        self.norm = nn.LayerNorm(width)
        self.expand = nn.Linear(width, width * 2)
        self.temporal = nn.Conv1d(width, width, 7, groups=width)
        self.project = nn.Linear(width, width)

    def forward(self, x):
        x = x + .5 * self.pre(x)
        x = self.frequency(x.transpose(1, 2)).transpose(1, 2)
        x = self.time(x)
        y = F.glu(self.expand(self.norm(x)), dim=-1).flatten(0, 1).transpose(1, 2)
        y = F.silu(self.temporal(F.pad(y, (6, 0)))).transpose(1, 2).reshape_as(x)
        x = x + self.project(y)
        return x + .5 * self.post(x)


class CausalRes2Block(nn.Module):
    def __init__(self, width, dilation):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.expand = nn.Linear(width, width)
        self.branches = nn.ModuleList(nn.Conv1d(width // 4, width // 4, 3, dilation=dilation)
                                      for _ in range(3))
        self.fusion = nn.ModuleList(nn.Linear(width // 2, width // 4) for _ in range(2))
        self.project = nn.Linear(width, width)
        self.left = 2 * dilation

    def forward(self, x):
        base, *groups = self.expand(self.norm(x)).chunk(4, dim=-1)
        outputs = [base]
        for index, (layer, group) in enumerate(zip(self.branches, groups)):
            if index:
                previous = outputs[-1]
                gate = self.fusion[index - 1](torch.cat((previous, group), dim=-1)).sigmoid()
                group = group + gate * previous
            outputs.append(F.silu(layer(F.pad(group.transpose(1, 2), (self.left, 0))).transpose(1, 2)))
        return x + self.project(torch.cat(outputs, dim=-1))


class ActivityHead(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.input = nn.Linear(width, 256)
        self.depthwise = nn.ModuleList(nn.Conv1d(256, 256, 5, groups=256, dilation=d) for d in (1, 2))
        self.mix = nn.ModuleList(nn.Sequential(nn.LayerNorm(256), nn.Linear(256, 256), nn.GELU(),
                                               nn.Linear(256, 256)) for _ in range(2))
        self.downsample = nn.Conv1d(256, 64, 5, stride=5)
        self.output = nn.Conv1d(64, 1, 1)

    def forward(self, x):
        x = self.input(x)
        for dilation, depthwise, mix in zip((1, 2), self.depthwise, self.mix):
            x = x + mix(depthwise(F.pad(x.transpose(1, 2), (4 * dilation, 0))).transpose(1, 2))
        return self.output(F.gelu(self.downsample(x.transpose(1, 2)))).squeeze(1)


class DuoEmbed(nn.Module):
    """Two local slots per 16 kHz, one-second mono input window."""

    def __init__(self, mel_profile="ears", *, auxiliary=True):
        super().__init__()
        if mel_profile not in ("ears", "canonical"):
            raise ValueError("mel_profile must be 'ears' or 'canonical'")
        self.mel_profile = mel_profile
        self.log_mel = EarsCausalLogMel() if mel_profile == 'ears' else CausalLogMel()
        self.encoder = nn.Sequential(Residual2D(1, 48, 2), Residual2D(48, 96, 2),
                                     Residual2D(96, 320, 4))
        self.band_position = nn.Parameter(torch.zeros(1, 5, 1, 320))
        self.temporal_position = nn.Parameter(torch.zeros(1, 1, 100, 320))
        self.separator = nn.Sequential(*(TFConformer(320) for _ in range(6)))
        self.mask = nn.Linear(320, 2)
        self.frame_act_head = ActivityHead(320)
        self.speaker_input = nn.Linear(320, 640)
        self.speaker_blocks = nn.Sequential(*(CausalRes2Block(640, d) for d in (1, 2, 3, 4) * 2))
        self.attention_pool = nn.Sequential(nn.LayerNorm(640), nn.Linear(640, 128), nn.Tanh(), nn.Linear(128, 640))
        self.embedding = nn.Sequential(nn.LayerNorm(1280), nn.Linear(1280, 192))
        self.aux_mel_head = nn.Conv2d(320, 16, 1) if auxiliary else None
        self.frozen_pool_gate = None

    def freeze_for_activity_calibration(self):
        if self.frozen_pool_gate is None:
            self.frozen_pool_gate = deepcopy(self.frame_act_head)
        self.requires_grad_(False)
        self.frame_act_head.requires_grad_(True)

    def encode(self, cmn_fbank):
        x = self.encoder(cmn_fbank.unsqueeze(1)).permute(0, 2, 3, 1)
        x = x + self.band_position + self.temporal_position[:, :, :x.shape[2]]
        x = self.separator(x)
        mask = self.mask(x).softmax(-1).permute(0, 3, 1, 2).unsqueeze(-1)
        return x.unsqueeze(1) * mask

    def forward_features(self, cmn_fbank, reconstruct=False):
        """Receive 100 already-normalized, left-aligned 80-bin Fbank frames."""
        if cmn_fbank.shape[1:] == (100, 80):
            cmn_fbank = cmn_fbank.transpose(1, 2)
        elif cmn_fbank.shape[1:] != (80, 100):
            raise ValueError("Expected CMN Fbank with shape [B, 80, 100] or [B, 100, 80]")
        slots = self.encode(cmn_fbank)
        batch, _, bands, frames, width = slots.shape
        routed = slots.flatten(0, 1)
        features = routed.mean(1)
        activity = self.frame_act_head(features)
        pooled_activity = activity if self.frozen_pool_gate is None else self.frozen_pool_gate(features)
        # A fixed floor keeps embeddings defined even when every frame is inactive.
        log_gate = pooled_activity.detach().float().sigmoid().clamp_min(.01).log().repeat_interleave(5, -1)
        speaker = self.speaker_blocks(self.speaker_input(features))
        attention = self.attention_pool(speaker)
        weights = (attention.float() + log_gate.unsqueeze(-1)).softmax(1)
        speaker = speaker.float()
        mean = (weights * speaker).sum(1)
        std = ((weights * speaker.square()).sum(1) - mean.square()).clamp_min(1e-5).sqrt()
        statistics = torch.cat((mean, std), -1)
        embedding = self.embedding(statistics)
        embedding = F.normalize(embedding.float(), dim=-1)
        mel = None
        if reconstruct and self.aux_mel_head is not None:
            mel = self.aux_mel_head(routed.permute(0, 3, 1, 2)).transpose(1, 2)
            mel = mel.reshape(batch, 2, bands * 16, frames)
        return Output(embedding.reshape(batch, 2, 192), activity.reshape(batch, 2, -1)[..., -5:], mel)

    def forward(self, waveform, reconstruct=False):
        if waveform.ndim != 2 or waveform.shape[1] != 16000 or not waveform.is_floating_point():
            raise ValueError("Expected floating point waveform [batch, 16000]")
        return self.forward_features(window_cmn(self.log_mel(waveform)).transpose(1, 2), reconstruct)
