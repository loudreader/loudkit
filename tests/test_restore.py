"""The studio clean-up of a reference recording, without its 1 GB of weights.

The networks are stand-ins saved as TorchScript; what is under test is what loudkit
owns: the encoder's input features, the length and rate of the answer, the pin on
somebody else's files, and who gets the step by default.
"""

from __future__ import annotations

import importlib
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

import loudkit
from loudkit import hub

torch = pytest.importorskip("torch")
pytest.importorskip("torchaudio")

from loudkit.models.restore import RESTORED_SAMPLE_RATE, _features, restore  # noqa: E402


class _Encoder(torch.nn.Module):
    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        return {"last_hidden_state": x}


class _Decoder(torch.nn.Module):
    """960 samples per stacked frame (20 ms at 48 kHz), as the real decoder answers."""

    def __init__(self, scale: float = 1.0) -> None:
        super().__init__()
        self.scale = scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.scale * x[:, :1].repeat_interleave(960, dim=2)


def _give(value: Any) -> Any:
    """A stand-in that answers ``value`` whatever it is asked."""
    return lambda *_args, **_kwargs: value


def _save(module: torch.nn.Module, path: Path) -> Path:
    # Private for the reason `restore` gives: torch 2.16 hides the public name.
    importlib.import_module("torch.jit._script").script(module).save(str(path))
    return path


def _clip(seconds: float, rate: int) -> np.ndarray:
    rng = np.random.default_rng(0)
    t = np.arange(round(seconds * rate)) / rate
    return (0.3 * np.sin(2 * np.pi * 180 * t) + 0.02 * rng.normal(size=t.size)).astype("f4")


@pytest.mark.parametrize("rate", [16_000, 22_050, 44_100, 48_000])
def test_the_answer_is_as_long_as_the_recording(tmp_path: Path, rate: int) -> None:
    encoder, decoder = (
        _save(_Encoder(), tmp_path / "e.pt"),
        _save(_Decoder(), tmp_path / "d.pt"),
    )
    out = restore(_clip(2.5, rate), rate, encoder=encoder, decoder=decoder)
    assert out.dtype == np.float32
    assert out.size == round(2.5 * RESTORED_SAMPLE_RATE)


def test_non_finite_audio_from_the_model_is_refused(tmp_path: Path) -> None:
    encoder = _save(_Encoder(), tmp_path / "e.pt")
    decoder = _save(_Decoder(float("nan")), tmp_path / "d.pt")
    with pytest.raises(RuntimeError, match="non-finite"):
        restore(_clip(2.0, 24_000), 24_000, encoder=encoder, decoder=decoder)


@pytest.mark.parametrize("frames", [100, 101])
def test_features_are_normalised_and_stacked_in_pairs(frames: int) -> None:
    wav = torch.from_numpy(_clip(1.5, 16_000))[: 400 + 160 * (frames - 1)]
    x = _features(wav)
    assert x.shape == (1, (frames + 1) // 2, 160)
    mel = x.reshape(-1, 80)[:frames]
    assert torch.allclose(mel.mean(dim=0), torch.zeros(80), atol=1e-3)
    assert torch.allclose(mel.var(dim=0), torch.ones(80), atol=1e-3)


def test_a_file_that_is_not_the_pinned_one_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = tmp_path / "feature_extractor_cpu.pt"
    fake.write_bytes(b"not the model")
    monkeypatch.setattr(hub, "_hub", _give(None))
    monkeypatch.setattr(hub, "_cached_file", _give(fake))
    with pytest.raises(ValueError, match="not the pinned"):
        hub.resolve_restorer()


def test_offline_the_refusal_names_the_way_out(monkeypatch: pytest.MonkeyPatch) -> None:
    class LocalEntryNotFoundError(Exception):
        pass

    def offline(**_kwargs: Any) -> None:
        raise LocalEntryNotFoundError

    monkeypatch.setattr(hub, "_hub", _give(SimpleNamespace(hf_hub_download=offline)))
    monkeypatch.setattr(hub, "_cached_file", _give(None))
    with pytest.raises(FileNotFoundError, match="--no-studio"):
        hub.resolve_restorer()


def test_the_enroller_hears_the_restored_clip(monkeypatch: pytest.MonkeyPatch) -> None:
    import loudkit.backends.torch_backend as backend
    import loudkit.models.restore as module

    heard: list[tuple[np.ndarray, int]] = []

    class StopHereError(Exception):
        pass

    class Enroller:
        def enroll(self, samples: np.ndarray, rate: int, *, name: str) -> None:
            heard.append((samples, rate))
            raise StopHereError

    clean = np.full(48_000 * 3, 0.25, np.float32)
    monkeypatch.setattr(hub, "resolve_restorer", _give((Path("e"), Path("d"))))
    monkeypatch.setattr(module, "restore", _give(clean))
    monkeypatch.setattr(hub, "resolve_enrollment_checkpoint", _give(Path("c")))
    monkeypatch.setattr(hub, "resolve_voice_encoder", _give(Path("v")))
    monkeypatch.setattr(backend, "build_torch_enroller", _give(Enroller()))
    clip = _clip(3.0, 24_000)
    for studio, rate in ((None, 48_000), (True, 48_000), (False, 24_000)):
        with pytest.raises(StopHereError):
            loudkit.enroll(clip, "a/b", studio=studio)
        samples, got = heard.pop()
        assert got == rate
        np.testing.assert_array_equal(samples, clip if studio is False else clean)


@pytest.mark.parametrize(("studio", "rate"), [(None, 24_000), (True, 48_000)])
def test_a_graph_device_cleans_only_when_asked(
    monkeypatch: pytest.MonkeyPatch, studio: bool | None, rate: int
) -> None:
    import loudkit.backends.graph_enroll as graphs
    import loudkit.models.restore as module

    class StopHereError(Exception):
        pass

    class Enroller:
        def enroll(self, _samples: np.ndarray, got: int, *, name: str) -> None:
            assert got == rate
            raise StopHereError

    monkeypatch.setattr(loudkit, "_require_runtime", _give(None))
    monkeypatch.setattr(loudkit, "_require_device", _give(None))
    monkeypatch.setattr(hub, "resolve_restorer", _give((Path("e"), Path("d"))))
    monkeypatch.setattr(module, "restore", _give(np.full(48_000 * 3, 0.25, np.float32)))
    monkeypatch.setattr(graphs, "build_graph_enroller", _give(Enroller()))
    with pytest.raises(StopHereError):
        loudkit.enroll(_clip(3.0, 24_000), "a/b", device="onnx", studio=studio)
