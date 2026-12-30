# Codec-SUPERB: Sound Codec Speech Processing Universal Performance Benchmark

<div align="center">

![Overview](img/Overview.png)

[![Project Page](https://img.shields.io/badge/Project-Page-Green?style=for-the-badge)](https://eric-lam.com/Codec-SUPERB/)
[![Paper](https://img.shields.io/badge/Paper-Arxiv-red?style=for-the-badge)](https://arxiv.org/abs/2402.13071)

**Official project repository for the Codec-SUPERB benchmark and codec-superb-tiny regression results.**

</div>

---

[Benchmark script](benchmark.sh) · [Dependencies](requirements.txt) · [Documentation](docs) · [Results](results)

## 📖 Introduction

**Codec-SUPERB** evaluates neural sound codec models through downstream speech, audio, and music tasks. The benchmark focuses on whether codec tokenization and reconstruction preserve task-relevant information, and it provides a unified protocol for comparing codec families under consistent evaluation conditions.

---

## ✨ Key Features

* 🚀 **Out-of-the-Box Interface**: Intuitive API for easy integration and rapid experimentation with diverse codec models.
* 📊 **Multi-Perspective Leaderboard**: Comprehensive assessment across various speech processing dimensions with rankings for competitive transparency.
* 🏗️ **Standardized Environment**: Ensures fair and consistent comparisons by using uniform testing conditions for all models.
* 📚 **Unified Datasets**: Curated collection of datasets testing a wide range of real-world speech processing scenarios.
* ⚡ **Batch Processing Support**: Highly optimized batch encoding/decoding for significant performance speedups.

---

## 🛠️ Installation

```bash
# Clone the repository
git clone https://github.com/voidful/Codec-SUPERB.git
cd Codec-SUPERB

# Install dependencies
pip install -r requirements.txt
```

---

## 🚀 Quick Start

### List and Load Codecs

To see one name per line or filter by prefix, run from the repository root.

```bash
python -m SoundCodec.list_codecs
python -m SoundCodec.list_codecs dac
python -m SoundCodec.list_codecs llmcodec --check --json
```

The plain list needs only Python. `--check` looks for top-level modules and
reads cached weights without loading a codec, downloading files or running
inference. Exit 0 requires every selected wrapper to have discoverable modules
and a matching checkpoint. Exit 1 means at least one check is incomplete or
failed. An unknown prefix exits 2. `--json` includes missing module names and
the checkpoint path when known.

| Weight status | Meaning |
| --- | --- |
| `verified` | Local bytes match the reference SHA-256 |
| `missing` / `unreadable` | File absent from the expected cache or could not be read |
| `invalid` | Bytes differ, possibly because a different version was cached |
| `unknown` / `unchecked` | Cache lookup unavailable or no reference for this wrapper |

[Reference files](SoundCodec/weight_references.py) record the pinned versions
and SHA-256 values. The five [24 kHz EnCodec wrappers](SoundCodec/check_encodec.py)
share one checkpoint. Run from the same directory as your experiment because
several loaders use relative paths. AudioDec needs both the encoder and vocoder.
SQCodec needs five weights per configuration. Use `--json` to identify a
missing component. Reading the entire cache can take time, so filter first.

Checks exclude auxiliary configs and additional assets. Module discovery
cannot verify API versions, device support or whether a loader will try to
refresh a cache. For example, older S3Tokenizer versions lack v3 support.

The list shows registered implementations. It does not check installed packages, cached weights or GPU support. Listing works offline. For the EnCodec example install `encodec` in an environment with compatible PyTorch and torchaudio versions. The first load downloads the 24 kHz weights (about 89 MiB). Before going offline, run the load step once with the same Torch cache.

To check the local 24 kHz EnCodec wrappers before going offline, run
`python -m SoundCodec.check_encodec`. This imports the required packages and
compares the cached 93,171,529-byte checkpoint with its expected SHA-256.
It prints JSON and exits with code 1 for missing dependencies or unverified
weights. It does not download or deserialize weights, select a device or
test audio quality. Other codec families are outside this check.

To exercise batching **without downloading weights**, run `python -m pytest SoundCodec/test/test_encodec_frames.py`. These tests use synthetic frames to check ordering and lengths.

```python
from SoundCodec import codec

# List registered implementations
print(*codec.list_codec(), sep="\n")

# Load a specific codec
model = codec.load_codec('encodec_24k_6bps')
```

### Single Audio Processing

```python
import soundfile as sf

# Use the included clip from the repository root. EnCodec accepts mono arrays.
waveform, sample_rate = sf.read('SoundCodec/test/sample1_16k.wav', dtype='float32', always_2d=True)
data_item = {'audio': {'array': waveform.mean(axis=1), 'sampling_rate': sample_rate}}

# Extract discrete units
sound_unit = model.extract_unit(data_item).unit

# Reconstruct audio
reconstructed = model.synth(data_item, local_save=False)['audio']['array']
```

---

## ⚡ Advanced Usage: Batch Processing

Codec-SUPERB supports efficient batch operations, typically providing **3-5x performance improvement** on GPU.

```python
# Reuse the signal loaded above. Direct EnCodec decoding returns 24 kHz audio.
# Use batch_synth to restore each input rate.
data_list = [
    {'audio': {'array': clip.mean(axis=1), 'sampling_rate': sample_rate}}
    for clip in (waveform[:8000], waveform[:16000])
]

# Option 1: Batch extraction and decoding (Recommended)
batch_extracted = model.batch_extract_unit(data_list)
batch_decoded = model.batch_decode_unit(batch_extracted)

# Option 2: Complete batch synthesis pipeline
results = model.batch_synth(data_list, local_save=False)
```

> [!TIP]
> Grouping samples by similar lengths can further optimize batch processing efficiency.

---

## 🎯 Benchmarking & Leaderboard

The website leaderboard is generated from reruns on [voidful/codec-superb-tiny](https://huggingface.co/datasets/voidful/codec-superb-tiny), a 6,000-row Hugging Face subset with Speech, Audio, and Music splits. The dataset download is about 3.2 GB, so prefer targeted model reruns and cleanup flags when working on shared disks.

### Tiny Rerun Command

Run targeted codecs directly on the tiny dataset without saving reconstructed audio files:

```bash
PYTHONPATH=. python3 scripts/benchmarking.py \
    --dataset voidful/codec-superb-tiny \
    --models llmcodec bigcodec_1k auv \
    --max_workers 1 \
    --output_dir results/codec-superb-tiny \
    --no_save_audio \
    --cleanup_cache
```

`--no_save_audio` prevents large `reconstructed_*` folders, `--cleanup_cache` removes the temporary `cache_original` directory after evaluation, and `--output_dir` keeps result JSON files under `results/codec-superb-tiny/`. Omit `--cleanup_cache` only when you intentionally want to reuse the cached original WAVs for another immediate run.

### Update the Web Leaderboard

After benchmark JSON files are generated, rebuild the React data file:

```bash
python3 scripts/update_leaderboard.py
```

The updater scans `results/codec-superb-tiny/*codec-superb-tiny*evaluation_results*.json`, ignores temporary cache directories, excludes `llmcodec_abl_*` variants from the published leaderboard, and writes `web/src/results/data.js`.

### Current Tiny Rerun Results

The committed tiny result artifacts live in `results/codec-superb-tiny/`. The generated website shows per-metric direction labels, BPS/TPS grouped visual analysis, and the full sortable table.

### Optional Pre-Synthesized Workflow

For larger sweeps where repeated metric runs are needed, you can still create a synthesized dataset first. This uses more disk space because each codec split is materialized.

```bash
PYTHONPATH=. python3 scripts/dataset_creator.py \
    --dataset voidful/codec-superb-tiny \
    --specific_codecs llmcodec bigcodec_1k auv

PYTHONPATH=. python3 scripts/benchmarking.py \
    --dataset datasets/voidful/codec-superb-tiny_synth \
    --models llmcodec bigcodec_1k auv \
    --output_dir results/codec-superb-tiny \
    --no_save_audio
```

### Submit Results

1. Locate the generated JSON file under `results/codec-superb-tiny/`, such as `voidful_codec-superb-tiny_evaluation_results*.json` for direct tiny reruns or `datasets_voidful_codec-superb-tiny_synth_evaluation_results*.json` for pre-synthesized reruns.
2. Open a **New Issue** in this repository titled `New Benchmark Result: [Codec Name]`.
3. Attach the JSON file or paste its content.

---

## 🛡️ Encode-Only Codec Support

Certain codecs (e.g., `s3tokenizer`) focus on tokenization and do not support reconstruction. Codec-SUPERB handles these automatically:

* **Benchmarking**: Automatically skipped during reconstruction evaluation.
* **API**: Raises `NotImplementedError` if `decode_unit` is called, with clear messaging.

---

## 🧪 Testing

```bash
# Run all tests
python -m pytest SoundCodec/test/

# Initialize codecs and run synthesis (may download multiple large checkpoints)
PYTHONPATH=. python3 scripts/check_all_codecs.py
```

---

## 📝 Citation

If you use Codec-SUPERB in your research, please cite:
ACL:  
```bibtex
@inproceedings{wu-etal-2024-codec,
    title = "Codec-{SUPERB}: An In-Depth Analysis of Sound Codec Models",
    author = "Wu, Haibin and Chung, Ho-Lam and Lin, Yi-Cheng and Wu, Yuan-Kuei and Chen, Xuanjun and Pai, Yu-Chi and Wang, Hsiu-Hsuan and Chang, Kai-Wei and Liu, Alexander and Lee, Hung-yi",
    booktitle = "Findings of the Association for Computational Linguistics: ACL 2024",
    year = "2024",
    url = "https://aclanthology.org/2024.findings-acl.616",
    doi = "10.18653/v1/2024.findings-acl.616",
    pages = "10330--10348",
}
```

SLT:  
```bibtex
@article{wu2024codec,
  title={Codec-superb: An in-depth analysis of sound codec models},
  author={Wu, Haibin and Chung, Ho-Lam and Lin, Yi-Cheng and Wu, Yuan-Kuei and Chen, Xuanjun and Pai, Yu-Chi and Wang, Hsiu-Hsuan and Chang, Kai-Wei and Liu, Alexander H and Lee, Hung-yi},
  journal={arXiv preprint arXiv:2402.13071},
  year={2024}
}
```

Arxiv:  
```bibtex
@article{wu2024towards,
  title={Towards audio language modeling-an overview},
  author={Wu, Haibin and Chen, Xuanjun and Lin, Yi-Cheng and Chang, Kai-wei and Chung, Ho-Lam and Liu, Alexander H and Lee, Hung-yi},
  journal={arXiv preprint arXiv:2402.13236},
  year={2024}
}
```
---

## 🤝 Contribution & License

Contributions are highly encouraged! See [CONTRIBUTING.md](CONTRIBUTING.md) for details.
This project is licensed under the **MIT License**.

---

<div align="center">
Developed with ❤️ by the Codec-SUPERB Team
</div>
