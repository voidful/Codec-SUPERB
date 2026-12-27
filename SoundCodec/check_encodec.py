"""Inspect local dependencies and weights for the 24 kHz EnCodec wrappers."""
import hashlib
import importlib
import json
from pathlib import Path

from SoundCodec.codec import list_codec


CHECKPOINT = "encodec_24khz-d7cc33bc.th"
SHA256 = "d7cc33bcf1aad7f2dad9836f36431530744abeace3ca033005e3290ed4fa47bf"


def weight_status(path, *, expected=None):
    """Read raw bytes only. Do not download or deserialize a model."""
    if expected is None:
        expected = SHA256
    digest = hashlib.sha256()
    try:
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
    except FileNotFoundError:
        return "missing"
    except OSError:
        return "unreadable"
    return "verified" if digest.hexdigest() == expected else "invalid"


def check():
    wrappers = [name for name in list_codec() if name.startswith("encodec_24k_")]
    errors = {}
    path = None
    for name in ("torch", "numpy", "torchaudio", "encodec"):
        try:
            module = importlib.import_module(name)
            if name == "torch":
                path = Path(module.hub.get_dir()) / "checkpoints" / CHECKPOINT
            if name == "encodec":
                getattr(module.EncodecModel, "encodec_model_24khz")
                getattr(importlib.import_module("encodec.utils"), "convert_audio")
        except Exception as exc:
            # Binary dependencies can raise OSError or RuntimeError during import.
            errors[name] = f"{type(exc).__name__}: {exc}"
    return {
        "wrappers": wrappers,
        "import_errors": errors,
        "checkpoint": str(path) if path is not None else None,
        "weights": weight_status(path) if path is not None else "unknown",
    }


def main():
    report = check()
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["wrappers"] and not report["import_errors"] and report["weights"] == "verified" else 1


if __name__ == "__main__":
    raise SystemExit(main())
