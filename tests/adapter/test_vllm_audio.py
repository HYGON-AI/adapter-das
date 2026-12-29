from io import BytesIO
import sys
from types import ModuleType
from unittest.mock import Mock
import struct
import wave

import numpy as np
import pytest

from hcu_adapter.bridges import vllm_audio as bridge
from hcu_adapter.bridges.vllm_audio import _read_wav, _wav_load_audio


def wav_bytes(values, *, channels=1, sample_rate=16000, width=2):
    output = BytesIO()
    with wave.open(output, "wb") as handle:
        handle.setnchannels(channels)
        handle.setsampwidth(width)
        handle.setframerate(sample_rate)
        handle.writeframes(b"".join(
            value.to_bytes(width, "little", signed=width != 1) for value in values
        ))
    return output


def test_read_wav_decodes_pcm_and_preserves_channels():
    data, rate = _read_wav(wav_bytes([-32768, 0, 32767]))
    assert rate == 16000
    assert data.shape == (1, 3)
    assert np.isclose(data[0, 0], -1.0)
    assert np.isclose(data[0, 2], 32767 / 32768)


def test_wav_loader_resamples_and_enforces_limits(monkeypatch):
    def resample(data, native_sr, target_sr):
        assert (native_sr, target_sr) == (16000, 8000)
        return data[:, ::2]

    monkeypatch.setattr(bridge, "_resample", resample)
    data, rate = _wav_load_audio(wav_bytes([0] * 160), sr=8000)
    assert rate == 8000
    assert data.shape == (80,)
    with pytest.raises(ValueError, match="maximum allowed duration"):
        _wav_load_audio(wav_bytes([0] * 160), sr=16000, max_duration_s=0.001)


@pytest.mark.parametrize("width", [1, 2, 3, 4])
def test_pcm_signedness_and_scale(width):
    half = 1 << (8 * width - 1)
    mid = 128 if width == 1 else 0
    values, _ = _read_wav(wav_bytes([mid - half, mid, mid + half - 1], width=width))
    assert values.dtype == np.float32
    np.testing.assert_allclose(values[0], [-1, 0, 1 - 1 / half])


@pytest.mark.parametrize("limits", [
    {"max_duration_s": .001}, {"max_decode_bytes": 639},
    {"max_decode_bytes": 1000, "sr": 32000},
])
def test_limits_before_read(monkeypatch, limits):
    stream = wav_bytes([128] * 160, width=1)
    monkeypatch.setattr(wave.Wave_read, "readframes", lambda *_: pytest.fail("read PCM"))
    with pytest.raises(ValueError, match="VLLM_MAX_AUDIO_DECODE"):
        _read_wav(stream, **limits)


@pytest.mark.parametrize("source,target", [(44101, 16000), (16000, 44101)])
def test_large_resample_grid_rejected_before_pcm_read(monkeypatch, source, target):
    stream = wav_bytes([0] * 1000, sample_rate=source)
    monkeypatch.setattr(wave.Wave_read, "readframes", lambda *_: pytest.fail("read PCM"))
    monkeypatch.setattr(bridge, "_resample", lambda *_: pytest.fail("resampled"))
    with pytest.raises(ValueError, match="resampling kernel limit"):
        _wav_load_audio(stream, sr=target, max_decode_bytes=16384)


@pytest.mark.parametrize("source", [8000, 11025, 16000, 22050, 24000, 44100, 48000, 96000])
def test_common_resampling_ratios_keep_existing_path(monkeypatch, source):
    resample = Mock(side_effect=lambda data, *_: data)
    monkeypatch.setattr(bridge, "_resample", resample)
    data, rate = _wav_load_audio(wav_bytes([0], sample_rate=source), sr=16000)
    assert rate == 16000 and data.shape == (1,)
    assert resample.call_count == int(source != rate)


def test_resample_grid_includes_filter_padding(monkeypatch):
    # 48k -> 16k reduces to 3:1 with a half-width of 19.
    monkeypatch.setattr(bridge, "_MAX_KERNEL_ELEMENTS", 41)
    bridge._check_resample_size(48000, 16000)
    monkeypatch.setattr(bridge, "_MAX_KERNEL_ELEMENTS", 40)
    with pytest.raises(ValueError, match="resampling kernel limit"):
        bridge._check_resample_size(48000, 16000)
    assert _wav_load_audio(wav_bytes([0], sample_rate=44101), sr=None)[1] == 44101


def test_exact_decoded_budget_and_truncation(tmp_path):
    stream = wav_bytes([-32768, 0, 0, 16384], channels=2)
    path = tmp_path / "stereo.WAV"
    path.write_bytes(stream.getvalue())
    assert bridge._is_wav(path)
    data, sr = _wav_load_audio(path, sr=None, max_decode_bytes=16)
    np.testing.assert_equal(data, [-.5, .25])
    assert sr == 16000
    with pytest.raises(ValueError, match="Truncated"):
        _read_wav(BytesIO(stream.getvalue()[:-2]))
    with pytest.raises(ValueError, match="Invalid"):
        _read_wav(BytesIO(b"RIFF" + struct.pack("<I", 4) + b"WAVE"))


@pytest.mark.parametrize("channels,tail", [(1, b"\x01"), (2, b"\x01\x02")])
def test_reject_incomplete_final_pcm_frame(channels, tail):
    raw = bytearray(wav_bytes([0] * channels, channels=channels).getvalue())
    # Declare the partial frame as data. A RIFF pad byte is outside that chunk.
    raw.extend(tail)
    struct.pack_into("<I", raw, 40, len(raw) - 44)
    if len(raw) % 2:
        raw.append(0)
    struct.pack_into("<I", raw, 4, len(raw) - 8)
    with pytest.raises(ValueError, match="Truncated"):
        _read_wav(BytesIO(raw))


@pytest.mark.parametrize("channels,width", [(1, 2), (2, 2), (1, 3), (2, 4)])
def test_missing_partial_tail_at_eof(monkeypatch, channels, width):
    raw = bytearray(wav_bytes([0] * channels * 2, channels=channels, width=width).getvalue())
    struct.pack_into("<I", raw, 4, len(raw) - 8 + 1)
    struct.pack_into("<I", raw, 40, len(raw) - 44 + 1)
    monkeypatch.setattr(wave.Wave_read, "readframes", lambda *_: pytest.fail("read PCM"))
    with pytest.raises(ValueError, match="Truncated"):
        _read_wav(BytesIO(raw))


def test_wav_with_ancillary_chunk_before_pcm():
    raw = bytearray(wav_bytes([0, 16384]).getvalue())
    raw[36:36] = b"JUNK" + struct.pack("<I", 3) + b"abc\x00"
    struct.pack_into("<I", raw, 4, len(raw) - 8)
    stream = BytesIO(raw)
    samples, _ = _read_wav(stream)
    assert not stream.closed
    np.testing.assert_equal(samples[0], [0, .5])


def test_truncated_ancillary_chunk_is_a_decode_error():
    # The optional chunk claims more bytes than remain in the RIFF container.
    stream = BytesIO(b"RIFF" + struct.pack("<I", 16) + b"WAVEJUNK"
                     + struct.pack("<I", 16) + bytes(4))
    with pytest.raises(ValueError, match="Invalid or unsupported PCM WAV"):
        _read_wav(stream)


def test_odd_sized_pcm_chunk_allows_riff_padding():
    raw = bytearray(wav_bytes([128, 64, 192], width=1).getvalue())
    raw.append(0)
    struct.pack_into("<I", raw, 4, len(raw) - 8)
    samples, _ = _read_wav(BytesIO(raw))
    np.testing.assert_equal(samples[0], [0, -.5, .5])


@pytest.fixture
def core_audio(monkeypatch):
    mm = ModuleType("vllm.multimodal")
    mm.audio = ModuleType("vllm.multimodal.audio")
    mm.audio.resample_audio_torchaudio = lambda audio, **kwargs: audio
    monkeypatch.setitem(sys.modules, mm.__name__, mm)
    monkeypatch.setitem(sys.modules, mm.audio.__name__, mm.audio)
    return mm.audio


def test_direct_wav_resampling_uses_core_thread_guards(monkeypatch, core_audio):
    convert = Mock(side_effect=lambda data, **kwargs: data[:, ::2])
    monkeypatch.setattr(core_audio, "resample_audio_torchaudio", convert)
    samples, rate = _wav_load_audio(wav_bytes([0] * 160), sr=8000)
    assert samples.shape == (80,) and rate == 8000
    assert convert.call_count == 1
    assert convert.call_args.kwargs == {"orig_sr": 16000, "target_sr": 8000}


@pytest.mark.parametrize("channels", [1, 2])
def test_deferred_wav_output_budget(monkeypatch, core_audio, channels):
    media = ModuleType("vllm.multimodal.media")
    media.audio = ModuleType("vllm.multimodal.media.audio")
    media.audio.load_audio = Mock(side_effect=ImportError)
    media.audio.load_audio._hcu_wav_fallback = False
    monkeypatch.setitem(sys.modules, media.__name__, media)
    convert = Mock(side_effect=lambda data, **kwargs: data)
    convert._hcu_wav_guard = False
    core_audio.resample_audio_torchaudio = convert
    assert bridge.install()

    # Two frames at 12 kHz round up to three at 16 kHz, per channel.
    def load(limit):
        stream = wav_bytes([0] * (2 * channels), sample_rate=12000, channels=channels)
        return media.audio.load_audio(stream, sr=None, mono=channels == 1, max_decode_bytes=limit)

    data, rate = load(12 * channels - 1)
    resample = core_audio.resample_audio_torchaudio
    with pytest.raises(ValueError, match="VLLM_MAX_AUDIO_DECODE_BYTES"):
        resample(data, orig_sr=rate, target_sr=16000)
    convert.assert_not_called()
    for limit in (12 * channels, None):
        data, rate = load(limit)
        assert resample(data, orig_sr=rate, target_sr=16000) is data
    assert convert.call_count == 2


def test_deferred_wav_guard_at_parser_target_rate(monkeypatch, core_audio):
    media = ModuleType("vllm.multimodal.media")
    media.audio = ModuleType("vllm.multimodal.media.audio")

    def missing(*args, **kwargs):
        raise ImportError

    media.audio.load_audio = missing
    monkeypatch.setitem(sys.modules, media.__name__, media)
    calls = []

    def convert(audio, **kwargs):
        calls.append(kwargs)
        return audio

    core_audio.resample_audio_torchaudio = convert
    assert bridge.install()
    # Core passes the native (samples, rate) tuple to the model's parser.
    samples, rate = media.audio.load_audio(wav_bytes([0], sample_rate=44101), sr=None)
    resample = core_audio.resample_audio_torchaudio
    with pytest.raises(ValueError, match="resampling kernel limit"):
        resample(samples, orig_sr=rate, target_sr=16000.0)
    assert calls == []
    assert resample(samples, orig_sr=int(rate), target_sr=16000) is samples
    samples, rate = media.audio.load_audio(wav_bytes([0], sample_rate=44100), sr=None)
    assert resample(samples, orig_sr=rate, target_sr=16000) is samples
    assert len(calls) == 2


def test_install_preserves_core_and_explicit_backends(monkeypatch, core_audio):
    media = ModuleType("vllm.multimodal.media")
    media.audio = ModuleType("vllm.multimodal.media.audio")
    original = media.audio.load_audio = Mock(return_value="core")
    original._hcu_wav_fallback = False
    monkeypatch.setitem(sys.modules, media.__name__, media)
    assert bridge.install()
    assert not bridge.install()
    load = media.audio.load_audio
    wav = wav_bytes([0, 16384])
    assert load(wav, sr=None) == "core"
    original.side_effect = ValueError("invalid audio")
    with pytest.raises(ValueError, match="invalid audio"):
        load(wav, sr=None)
    original.side_effect = ImportError("unavailable")
    for backend in ("pyav", "soundfile", "torchcodec"):
        with pytest.raises(ImportError, match="unavailable"):
            load(wav, backend=backend)
    other = BytesIO(b"fLaC" + bytes(12))
    other.seek(2)
    with pytest.raises(ImportError, match="unavailable"):
        load(other, sr=None)
    assert other.tell() == 2
    data, rate = load(wav, backend="auto", sr=None)
    np.testing.assert_equal(data, [0, .5])
    assert rate == 16000


def test_fallback_preserves_stereo_and_rejects_bad_target_rate():
    stream = wav_bytes([-32768, 0, 0, 16384], channels=2)
    data, sr = _wav_load_audio(stream, mono=False, sr=None)
    np.testing.assert_equal(data, [[-1, 0], [0, .5]])
    assert sr == 16000
    with pytest.raises(ValueError, match="sample rate"):
        _wav_load_audio(stream, sr=0)
