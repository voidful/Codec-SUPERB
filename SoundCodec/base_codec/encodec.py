import torch
from SoundCodec.base_codec.general import ExtractedUnit, BaseCodec, BatchExtractedUnit


class EncodecBaseCodec(BaseCodec):
    def __init__(self):
        try:
            from encodec import EncodecModel
            from encodec.utils import convert_audio
            self.EncodecModel = EncodecModel
            self.convert_audio = convert_audio
        except ImportError:
            raise Exception("Please install encodec first. pip install encodec")
        self.model = None
        super().__init__()

    def config(self):
        if self.model is None:
            self.model = self.EncodecModel.encodec_model_24khz().to(self.device)
        self.model.set_target_bandwidth(6.0)
        self.setting = "encodec_24khz_6.0"
        self.sampling_rate = 24_000

    def _waveform(self, data):
        audio = data["audio"]
        wav = torch.as_tensor(audio["array"], dtype=torch.float32)
        if wav.ndim != 1 or not wav.numel():
            raise ValueError("EnCodec expects a non-empty mono waveform shaped [samples]")
        wav = wav.unsqueeze(0)
        if audio["sampling_rate"] != self.sampling_rate:
            wav = self.convert_audio(wav, audio["sampling_rate"], self.sampling_rate, 1)
        return wav

    @torch.no_grad()
    def extract_unit(self, data):
        batch = self.batch_extract_unit([data])
        return ExtractedUnit(unit=batch.units[0], stuff_for_synth=batch.stuff_for_synth[0])

    @torch.no_grad()
    def decode_unit(self, stuff_for_synth):
        encoded_frames, original_shape = stuff_for_synth
        audio_values = self.model.decode(encoded_frames)[0]
        return audio_values[:, :original_shape].cpu().numpy()

    @torch.no_grad()
    def batch_extract_unit(self, data_list):
        """Encode equal lengths together without padding the shorter items' tokens."""
        groups = {}
        for index, data in enumerate(data_list):
            wav = self._waveform(data)
            groups.setdefault(wav.shape[-1], []).append((index, wav))

        units = [None] * len(data_list)
        synthesis = [None] * len(data_list)
        for length, group in groups.items():
            batch = torch.stack([wav for _, wav in group]).to(self.device)
            frames = self.model.encode(batch)
            for i, (index, _) in enumerate(group):
                # A scale may be absent for unnormalized codecs. Keep the batch
                # dimension for decode, even when this group contains one clip.
                item_frames = [
                    (codes[i:i + 1], None if scale is None else scale[i:i + 1])
                    for codes, scale in frames
                ]
                units[index] = torch.cat([codes[0] for codes, _ in item_frames], dim=-1)
                synthesis[index] = (item_frames, length)
        return BatchExtractedUnit(units, synthesis, len(data_list))

    def batch_synth(self, data_list, local_save=True):
        # The single-item path also handles file inputs and restores the input rate.
        if any(not isinstance(d["audio"], dict) or d["audio"].get("array") is None
               or d["audio"].get("sampling_rate") != self.sampling_rate for d in data_list):
            return [self.synth(d, local_save=local_save) for d in data_list]
        return super().batch_synth(data_list, local_save=local_save)


# For backward compatibility, keep the old class name
BaseCodec = EncodecBaseCodec
