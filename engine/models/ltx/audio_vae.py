"""LTX's sound decoder: latent -> mel spectrogram -> 16 kHz wave -> 48 kHz wave, in plain torch.

Ported from ComfyUI (GPL-3.0), comfy/ldm/lightricks/vae/causal_audio_autoencoder.py and vocoders/vocoder.py (whose
anti-aliased activations come from NVIDIA's BigVGAN, MIT). Weight names match the checkpoint's "audio_vae." and
"vocoder." parts. The layout is read from the file's header ("config" -> "audio_vae" and "vocoder").

The sound latent is [B, 8, T, 16]; one latent frame is 40 ms.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["SoundDecoder"]


def pixel_norm(x):
    return x / torch.sqrt(torch.mean(x ** 2, dim=1, keepdim=True) + 1e-6)


# --- latent -> mel ------------------------------------------------------------------------------

class CausalConv2d(nn.Module):
    """3x3 over (time, frequency): the whole time pad goes in front, the frequency pad on both sides."""

    def __init__(self, channels_in, channels_out, kernel=3, **kw):
        super().__init__()
        self.pad = ((kernel - 1) // 2, (kernel - 1) // 2, kernel - 1, 0)
        self.conv = nn.Conv2d(channels_in, channels_out, kernel, **kw)

    def forward(self, x):
        return self.conv(F.pad(x, self.pad))


class ResnetBlock(nn.Module):
    def __init__(self, channels_in, channels_out, **kw):
        super().__init__()
        self.conv1 = CausalConv2d(channels_in, channels_out, **kw)
        self.conv2 = CausalConv2d(channels_out, channels_out, **kw)
        self.nin_shortcut = CausalConv2d(channels_in, channels_out, kernel=1, **kw) if channels_in != channels_out else None

    def forward(self, x):
        h = self.conv1(F.silu(pixel_norm(x)))
        h = self.conv2(F.silu(pixel_norm(h)))
        return (x if self.nin_shortcut is None else self.nin_shortcut(x)) + h


class Upsample(nn.Module):
    def __init__(self, channels, **kw):
        super().__init__()
        self.conv = CausalConv2d(channels, channels, **kw)

    def forward(self, x):
        x = self.conv(F.interpolate(x, scale_factor=2.0, mode="nearest"))
        return x[:, :, 1:]                                       # 1 + 2n frames stay 1 + 2n


class MelDecoder(nn.Module):
    def __init__(self, ch, ch_mult, num_res_blocks, z_channels, out_ch, **kw):
        super().__init__()
        channels = ch * ch_mult[-1]
        self.conv_in = CausalConv2d(z_channels, channels, **kw)
        self.mid = nn.Module()
        self.mid.block_1 = ResnetBlock(channels, channels, **kw)
        self.mid.block_2 = ResnetBlock(channels, channels, **kw)
        levels = []
        for level in reversed(range(len(ch_mult))):
            stage = nn.Module()
            stage.block = nn.ModuleList()
            for _ in range(num_res_blocks + 1):
                stage.block.append(ResnetBlock(channels, ch * ch_mult[level], **kw))
                channels = ch * ch_mult[level]
            if level:
                stage.upsample = Upsample(channels, **kw)
            levels.insert(0, stage)
        self.up = nn.ModuleList(levels)
        self.conv_out = CausalConv2d(channels, out_ch, **kw)

    def forward(self, z):
        x = self.mid.block_2(self.mid.block_1(self.conv_in(z)))
        for level in reversed(range(len(self.up))):
            for block in self.up[level].block:
                x = block(x)
            if level:
                x = self.up[level].upsample(x)
        return self.conv_out(F.silu(pixel_norm(x)))


class Statistics(nn.Module):
    def __init__(self, width=128, **kw):
        super().__init__()
        self.register_buffer("std-of-means", torch.empty(width, **kw))
        self.register_buffer("mean-of-means", torch.empty(width, **kw))

    def un_normalize(self, latent):
        """[B, C, T, F] with the statistics lying over channels x frequencies, as the denoiser's tokens do."""
        b, c, t, f = latent.shape
        tokens = latent.permute(0, 2, 1, 3).reshape(b, t, c * f)
        tokens = tokens * self.get_buffer("std-of-means").to(tokens) + self.get_buffer("mean-of-means").to(tokens)
        return tokens.reshape(b, t, c, f).permute(0, 2, 1, 3)


# --- mel -> wave --------------------------------------------------------------------------------

class UpFilter(nn.Module):
    """Twice the samples through a fixed low-pass filter (stored in the file)."""

    def __init__(self, **kw):
        super().__init__()
        self.register_buffer("filter", torch.empty(1, 1, 12, **kw))

    def forward(self, x):
        c = x.shape[1]
        x = F.pad(x, (5, 5), mode="replicate")
        x = 2 * F.conv_transpose1d(x, self.filter.to(x).expand(c, -1, -1), stride=2, groups=c)
        return x[..., 15:-15]


class LowPass(nn.Module):
    def __init__(self, **kw):
        super().__init__()
        self.register_buffer("filter", torch.empty(1, 1, 12, **kw))

    def forward(self, x):
        c = x.shape[1]
        x = F.pad(x, (5, 6), mode="replicate")
        return F.conv1d(x, self.filter.to(x).expand(c, -1, -1), stride=2, groups=c)


class DownFilter(nn.Module):
    def __init__(self, **kw):
        super().__init__()
        self.lowpass = LowPass(**kw)

    def forward(self, x):
        return self.lowpass(x)


class SnakeBeta(nn.Module):
    def __init__(self, channels, **kw):
        super().__init__()
        self.alpha = nn.Parameter(torch.empty(channels, **kw))
        self.beta = nn.Parameter(torch.empty(channels, **kw))

    def forward(self, x):
        a = torch.exp(self.alpha.to(x))[None, :, None]
        b = torch.exp(self.beta.to(x))[None, :, None]
        return x + (1.0 / (b + 1e-9)) * torch.sin(x * a).pow(2)


class Activation(nn.Module):
    """A SnakeBeta run at twice the rate, so that the new frequencies it makes do not fold back."""

    def __init__(self, channels, **kw):
        super().__init__()
        self.act = SnakeBeta(channels, **kw)
        self.upsample = UpFilter(**kw)
        self.downsample = DownFilter(**kw)

    def forward(self, x):
        return self.downsample(self.act(self.upsample(x)))


class AMPBlock(nn.Module):
    def __init__(self, channels, kernel, dilations, **kw):
        super().__init__()
        self.convs1 = nn.ModuleList([nn.Conv1d(channels, channels, kernel, dilation=d, padding=(kernel * d - d) // 2, **kw)
                                     for d in dilations])
        self.convs2 = nn.ModuleList([nn.Conv1d(channels, channels, kernel, padding=(kernel - 1) // 2, **kw) for _ in dilations])
        self.acts1 = nn.ModuleList([Activation(channels, **kw) for _ in dilations])
        self.acts2 = nn.ModuleList([Activation(channels, **kw) for _ in dilations])

    def forward(self, x):
        for c1, c2, a1, a2 in zip(self.convs1, self.convs2, self.acts1, self.acts2):
            x = x + c2(a2(c1(a1(x))))
        return x


class Generator(nn.Module):
    """A BigVGAN v2: [B, 2, 64 mel, frames] -> [B, 2, samples]."""

    def __init__(self, config, **kw):
        super().__init__()
        if config.get("resblock") != "AMP1" or config.get("activation") != "snakebeta" or not config.get("stereo", True):
            raise ValueError("FunUI does not read this LTX vocoder: it is not the LTX 2.3 layout.")
        channels = config["upsample_initial_channel"]
        self.tanh = config.get("use_tanh_at_final", True)
        self.conv_pre = nn.Conv1d(128, channels, 7, padding=3, **kw)
        self.ups, self.resblocks = nn.ModuleList(), nn.ModuleList()
        self.kernels = len(config["resblock_kernel_sizes"])
        for rate, kernel in zip(config["upsample_rates"], config["upsample_kernel_sizes"]):
            self.ups.append(nn.ConvTranspose1d(channels, channels // 2, kernel, rate, padding=(kernel - rate) // 2, **kw))
            channels //= 2
            for k, dilations in zip(config["resblock_kernel_sizes"], config["resblock_dilation_sizes"]):
                self.resblocks.append(AMPBlock(channels, k, dilations, **kw))
        self.act_post = Activation(channels, **kw)
        self.conv_post = nn.Conv1d(channels, 2, 7, padding=3, bias=config.get("use_bias_at_final", True), **kw)

    def forward(self, mel, final=True):
        x = self.conv_pre(mel.flatten(1, 2))
        for i, up in enumerate(self.ups):
            x = up(x)
            blocks = self.resblocks[i * self.kernels:(i + 1) * self.kernels]
            x = sum(block(x) for block in blocks) / self.kernels
        x = self.conv_post(self.act_post(x))
        if not final:
            return x
        return torch.tanh(x) if self.tanh else x.clamp(-1, 1)


class STFT(nn.Module):
    def __init__(self, n_fft, **kw):
        super().__init__()
        self.register_buffer("forward_basis", torch.empty(n_fft + 2, 1, n_fft, **kw))
        self.register_buffer("inverse_basis", torch.empty(n_fft + 2, 1, n_fft, **kw))


class MelSTFT(nn.Module):
    """The log-mel spectrogram the bandwidth extension was trained on, with the file's own bases."""

    def __init__(self, n_fft, hop, mels, **kw):
        super().__init__()
        self.hop = hop
        self.stft_fn = STFT(n_fft, **kw)
        self.register_buffer("mel_basis", torch.empty(mels, n_fft // 2 + 1, **kw))

    def forward(self, wave):
        """[B, samples] -> [B, mels, frames]; each frame looks only at what came before it."""
        basis = self.stft_fn.forward_basis.to(wave)
        x = F.pad(wave[:, None], (basis.shape[-1] - self.hop, 0))
        real, imag = F.conv1d(x, basis, stride=self.hop).chunk(2, dim=1)
        return torch.log(torch.clamp(self.mel_basis.to(wave) @ torch.sqrt(real ** 2 + imag ** 2), min=1e-5))


def _hann_upsample(x, ratio):
    """`ratio` times the samples with a Hann-windowed sinc filter."""
    rolloff, lobes = 0.99, 6
    width = math.ceil(lobes / rolloff)
    size = 2 * width * ratio + 1
    t = (torch.arange(size) / ratio - width) * rolloff
    window = torch.cos(t.clamp(-lobes, lobes) * math.pi / lobes / 2) ** 2
    taps = (torch.sinc(t) * window * rolloff / ratio).view(1, 1, -1).to(x)
    c = x.shape[1]
    y = ratio * F.conv_transpose1d(F.pad(x, (width, width), mode="replicate"), taps.expand(c, -1, -1), stride=ratio, groups=c)
    return y[..., 2 * width * ratio:-(size - ratio)]


class Vocoder(nn.Module):
    """Mel -> 16 kHz wave, then a second generator adds what 48 kHz needs on top of a plain upsampling."""

    def __init__(self, config, **kw):
        super().__init__()
        extension = config["bwe"]
        self.vocoder = Generator(config["vocoder"], **kw)
        self.bwe_generator = Generator(extension, **kw)
        self.hop = extension["hop_length"]
        self.input_rate, self.sample_rate = extension["input_sampling_rate"], extension["output_sampling_rate"]
        self.mel_stft = MelSTFT(extension["n_fft"], self.hop, extension["num_mels"], **kw)

    def forward(self, mel):
        low = self.vocoder(mel)
        length = low.shape[-1] * self.sample_rate // self.input_rate
        low = F.pad(low, (0, -low.shape[-1] % self.hop))
        b, c, t = low.shape
        again = self.mel_stft(low.reshape(b * c, t))
        rest = self.bwe_generator(again.reshape(b, c, *again.shape[1:]), final=False)
        return torch.clamp(rest + _hann_upsample(low, self.sample_rate // self.input_rate), -1, 1)[..., :length]


class SoundDecoder(nn.Module):
    """The "audio_vae" part (decoder and statistics only: FunUI does not encode sound for LTX yet) and the vocoder."""

    def __init__(self, audio_config, vocoder_config, dtype=None, device=None):
        super().__init__()
        kw = {"dtype": dtype, "device": device}
        layout = audio_config["model"]["params"]["ddconfig"]
        if (layout.get("norm_type") != "pixel" or layout.get("causality_axis") != "height" or layout.get("attn_resolutions")
                or layout.get("mid_block_add_attention", True) or "bwe" not in vocoder_config):
            raise ValueError("FunUI does not read this LTX sound decoder: it is not the LTX 2.3 layout.")
        self.audio_vae = nn.Module()
        self.audio_vae.decoder = MelDecoder(layout["ch"], layout["ch_mult"], layout["num_res_blocks"], layout["z_channels"],
                                            layout["out_ch"], **kw)
        self.audio_vae.per_channel_statistics = Statistics(**kw)
        self.vocoder = Vocoder(vocoder_config, **kw)
        self.sample_rate = self.vocoder.sample_rate
        self.mel_bins = layout["mel_bins"]

    def forward(self, latent):
        """[B, 8, T, 16] normalized latent -> [B, 2, samples] at self.sample_rate, in the weights' dtype."""
        weight = self.audio_vae.decoder.conv_in.conv.weight
        latent = self.audio_vae.per_channel_statistics.un_normalize(latent.to(weight))
        mel = self.audio_vae.decoder(latent)[:, :, :latent.shape[2] * 4 - 3, :self.mel_bins]
        return self.vocoder(mel.transpose(2, 3))
