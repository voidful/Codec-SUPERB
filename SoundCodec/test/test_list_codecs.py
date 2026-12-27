import hashlib
import json
from unittest.mock import patch

import pytest

from SoundCodec import list_codecs
from SoundCodec.codec import list_codec
from SoundCodec.weight_references import WEIGHTS


def test_registry_matches_python_api_and_lists_without_imports(capsys):
    with patch.object(list_codecs, "inspect_local", side_effect=AssertionError):
        assert list_codecs.main([]) == 0
        assert capsys.readouterr().out.splitlines() == list_codec()
        assert list_codecs.main(["dac", "--json"]) == 0
        assert json.loads(capsys.readouterr().out) == ["dac_16k", "dac_24k", "dac_44k"]
    with pytest.raises(SystemExit) as error:
        list_codecs.main(["does-not-exist"])
    assert error.value.code == 2


def test_reference_entries_correspond_to_wrappers():
    names = set(list_codec())
    assert {n.split("_", 1)[0] for n in names} <= list_codecs.MODULES.keys()
    assert WEIGHTS.keys() == {n for n in names if not n.startswith("encodec_24k_")}
    for _, _, digests in WEIGHTS.values():
        assert digests and all(len(bytes.fromhex(d)) == 32 for d in digests.values())


def test_missing_wrong_and_matching_weights(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    name = "s3tokenizer_v1"
    digest = hashlib.sha256(b"expected").hexdigest()
    monkeypatch.setitem(WEIGHTS, name, ("xdg", "s3tokenizer", {"test.onnx": digest}))
    path = tmp_path / "s3tokenizer" / "test.onnx"
    path.parent.mkdir()
    assert list_codecs.inspect_local([name])[0]["weights"] == "missing"
    path.write_bytes(b"notright")
    assert list_codecs.inspect_local([name])[0]["weights"] == "invalid"
    path.write_bytes(b"expected")
    with patch.object(list_codecs, "find_spec", return_value=object()):
        assert list_codecs.main(["--check", "--json", "s3tokenizer_v2"]) == 1
        assert json.loads(capsys.readouterr().out)[0]["weights"] == "missing"
        assert list_codecs.inspect_local([name])[0]["weights"] == "verified"


def test_shared_checkpoint_read_once_per_run(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("TORCH_HOME", str(tmp_path))
    with patch.object(list_codecs, "find_spec", return_value=object()), \
            patch.object(list_codecs.check_encodec, "weight_status", return_value="verified") as read:
        assert list_codecs.main(["encodec_24k", "--check", "--json"]) == 0
        assert len(json.loads(capsys.readouterr().out)) == 5
        read.assert_called_once()
    monkeypatch.delitem(WEIGHTS, "spine")
    with patch.object(list_codecs, "find_spec", return_value=None):
        assert list_codecs.main(["spine", "--check", "--json"]) == 1
        row = json.loads(capsys.readouterr().out)[0]
        assert "spine" in row["missing_modules"] and row["weights"] == "unchecked"


def test_all_components_are_required(tmp_path, monkeypatch):
    name = "sqcodec_16k_3kbps"
    monkeypatch.setattr(list_codecs, "local_path", lambda kind, base, file: tmp_path / file)
    digest = hashlib.sha256(b"ok").hexdigest()
    _, _, files = WEIGHTS[name]
    assert len(files) == 5
    for filename in files:
        monkeypatch.setitem(files, filename, digest)
        (tmp_path / filename).write_bytes(b"ok")
    assert list_codecs.inspect_local([name])[0]["weights"] == "verified"
    (tmp_path / "encoder.pt").unlink()
    assert list_codecs.inspect_local([name])[0]["weights"] == "missing"
    (tmp_path / "decoder.pt").write_bytes(b"no")
    row = list_codecs.inspect_local([name])[0]
    assert row["weights"] == "invalid"
    assert sorted(f["status"] for f in row["files"]) == ["invalid", "missing"] + ["verified"] * 3
