"""Re-synthesise a noisy reference recording as clean speech before enrollment.

A profile copies the room along with the speaker: mains hum at 50 Hz in a donor's
clip came back in every sentence rendered from it. Filtering the clip leaves
whatever overlaps the voice, so this runs Sidon (Nakata and Saito, 2025, MIT)
instead: a w2v-BERT encoder tuned to predict the features of clean speech, and a
decoder that generates a new 48 kHz waveform from them.

It is a trade, so every caller can turn it off. Over 64 voices and
two sentences each, noise in rendered pauses fell by 6.9 dB (95 % interval 5.2 to 8.5)
and speaker similarity to the recording fell from 0.72 to 0.68.
See ``docs/guides/03-cloning-a-voice.md``.
"""

from __future__ import annotations

import importlib
import warnings
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .resample import resample

Waveform = NDArray[np.float32]

RESTORED_SAMPLE_RATE = 48_000
"""The decoder's own rate, whatever rate came in."""

_ENCODER_RATE = 16_000
_EDGE_PAD = 160
_TAIL_PAD = 24_000
"""1.5 s of silence after the clip, as upstream feeds it: without it the decoder
has no context past the last word."""

_PEAK = 0.9
_MEL_BINS = 80
_VAR_FLOOR = 1e-7


def _features(wav16: Any) -> Any:
    """w2v-BERT input: 80 Kaldi log-mel bins, normalised per bin, stacked in pairs.

    Written out rather than taken from ``transformers``, which would be a large
    dependency for one feature extractor.
    """
    import torch
    from torchaudio.compliance import kaldi

    mel = kaldi.fbank(wav16[None] * 32768.0, num_mel_bins=_MEL_BINS)
    mel = (mel - mel.mean(dim=0)) / torch.sqrt(mel.var(dim=0, unbiased=True) + _VAR_FLOOR)
    if mel.shape[0] % 2:
        # The extractor pads an odd frame count with ones, and the encoder is
        # given no mask, so the value is part of what it was run on.
        mel = torch.cat([mel, torch.ones_like(mel[:1])])
    return mel.reshape(1, mel.shape[0] // 2, 2 * _MEL_BINS)


def restore(wav: Waveform, sample_rate: int, *, encoder: Path, decoder: Path) -> Waveform:
    """``wav`` re-synthesised as clean speech at :data:`RESTORED_SAMPLE_RATE`, same length.

    On the CPU whatever device enrolls: loading the published CUDA archives took 55 s on
    a 3090 machine, the CPU ones 0.1 s, and there is one clip to clean.
    """
    import torch
    from torchaudio.functional import highpass_biquad

    # From the private module: torch 2.16 dropped `torch.jit.load` from the public one and
    # kept the function. The weights are published as TorchScript and nothing else.
    load_script: Any = importlib.import_module("torch.jit._serialization").load
    unoptimised: Any = importlib.import_module("torch.jit").optimized_execution

    peak = float(np.abs(wav).max())
    x = np.asarray(wav * (_PEAK / peak), dtype=np.float32)
    high = highpass_biquad(torch.from_numpy(x)[None], sample_rate, 50.0)[0].numpy()
    wav16 = resample(high, sample_rate, _ENCODER_RATE)
    padded = torch.from_numpy(np.pad(wav16, (_EDGE_PAD, _TAIL_PAD + _EDGE_PAD)))

    # Unoptimised on purpose: the profiling executor spent over four minutes
    # compiling the first call on a 3090, against 0.7 s per clip without it.
    with torch.inference_mode(), unoptimised(False), warnings.catch_warnings():
        # TorchScript is deprecated upstream; whoever is cloning a voice cannot act on that.
        warnings.simplefilter("ignore", FutureWarning)
        warnings.simplefilter("ignore", DeprecationWarning)
        encoder_net = load_script(str(encoder), map_location="cpu")
        hidden = encoder_net(_features(padded))["last_hidden_state"]
        del encoder_net
        decoder_net = load_script(str(decoder), map_location="cpu")
        out = decoder_net(hidden.transpose(1, 2)).reshape(-1).float().numpy()

    expected = round(wav.size * RESTORED_SAMPLE_RATE / sample_rate)
    if out.size < expected or not bool(np.isfinite(out[:expected]).all()):
        raise RuntimeError(
            f"the restoration model returned {out.size} samples for a clip of {expected}, "
            "or non-finite audio. Enroll with studio=False (--no-studio)."
        )
    return np.ascontiguousarray(out[:expected], dtype=np.float32)
