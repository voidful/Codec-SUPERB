import hashlib
import json
from types import SimpleNamespace
from unittest.mock import patch

from SoundCodec import check_encodec as check


def test_raw_cache_status(tmp_path, monkeypatch):
    path = tmp_path / "weights.th"
    assert check.weight_status(path) == "missing"
    assert check.weight_status(tmp_path) == "unreadable"
    path.write_bytes(b"fixture")
    assert check.weight_status(path) == "invalid"
    monkeypatch.setattr(check, "SHA256", hashlib.sha256(b"fixture").hexdigest())
    assert check.weight_status(path) == "verified"


def test_import_failure_is_reported(capsys):
    with patch.object(check.importlib, "import_module", side_effect=OSError("binary mismatch")):
        assert check.main() == 1
    obj = json.loads(capsys.readouterr().out)
    assert obj["checkpoint"] is None and obj["weights"] == "unknown"
    assert "binary mismatch" in obj["import_errors"]["torchaudio"]
    assert "encodec_24k_6bps" in obj["wrappers"]


def test_importable_with_cache(tmp_path, capsys, monkeypatch):
    module = SimpleNamespace(hub=SimpleNamespace(get_dir=lambda: tmp_path),
                             EncodecModel=SimpleNamespace(encodec_model_24khz=object()),
                             convert_audio=object())
    monkeypatch.setattr(check.importlib, "import_module", lambda name: module)
    monkeypatch.setattr(check, "SHA256", hashlib.sha256(b"fixture").hexdigest())
    folder = tmp_path / "checkpoints"
    folder.mkdir()
    (folder / check.CHECKPOINT).write_bytes(b"fixture")
    assert check.main() == 0
    assert json.loads(capsys.readouterr().out)["weights"] == "verified"
