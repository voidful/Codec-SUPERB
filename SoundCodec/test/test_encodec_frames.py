"""Frame-level tests with no model downloads."""
import numpy as np
import pytest
import torch

from SoundCodec.base_codec.encodec import EncodecBaseCodec
from SoundCodec.base_codec.general import save_audio


class Frames:
    def encode(self, wav):
        # Exercise multiple frames, absent scales and per-example scales.
        return [(wav[..., :2], None), (wav[..., 2:], wav[:, 0, :1])]

    def decode(self, frames):
        first, second = frames
        assert first[1] is None
        assert torch.equal(second[1], first[0][:, 0, :1])
        return torch.cat((first[0], second[0]), dim=-1)


def make_codec():
    codec = EncodecBaseCodec.__new__(EncodecBaseCodec)
    codec.device = "cpu"
    codec.sampling_rate = 24000
    codec.model = Frames()
    codec.supports_decode = True
    return codec


@pytest.mark.parametrize("lengths", [[], [3], [7, 4, 7, 5]])
def test_frames_are_reusable_and_not_padded(lengths):
    codec = make_codec()
    items = [{"audio": {"array": np.full(n, i + 1.0), "sampling_rate": 24000}}
             for i, n in enumerate(lengths)]
    batch = codec.batch_extract_unit(items)
    assert batch.batch_size == len(items)
    assert [list(u.shape) for u in batch.units] == [[1, n] for n in lengths]
    for _ in range(2):
        decoded = codec.batch_decode_unit(batch)
        assert len(decoded) == len(items)
        for item, wav in zip(items, decoded):
            np.testing.assert_array_equal(wav[0], item["audio"]["array"])


def test_synth_returns_units_and_validates_input():
    codec = make_codec()
    item = {"audio": {"array": np.ones(5), "sampling_rate": 24000}}
    assert codec.synth(item, local_save=False)["unit"].shape == (1, 5)
    with pytest.raises(ValueError, match="non-empty mono"):
        codec.extract_unit({"audio": {"array": [], "sampling_rate": 24000}})


def test_save_nonfinite_samples(tmp_path):
    import soundfile as sf

    path = tmp_path / "clip.wav"
    save_audio(torch.tensor([float("nan"), float("inf"), -float("inf")]), str(path), 24000)
    samples, rate = sf.read(path)
    assert rate == 24000
    np.testing.assert_allclose(samples, [0, .99, -.99], atol=1e-4)
