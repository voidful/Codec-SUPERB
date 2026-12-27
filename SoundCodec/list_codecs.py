"""List registered codecs or inspect local modules and cached checkpoint bytes."""
import argparse
from importlib.util import find_spec
import json
import os
from pathlib import Path

from SoundCodec import check_encodec
from SoundCodec.codec import list_codec
from SoundCodec.weight_references import WEIGHTS


# Top-level imports used by each family. Discoverability is a quick
# prerequisite check, not a guarantee of binary or API compatibility.
MODULES = {
    "academicodec": ("librosa", "nlp2"),
    "audiodec": ("AudioDec", "nlp2"),
    "auv": ("auv", "huggingface_hub", "nlp2"),
    "bigcodec": ("bigcodec", "huggingface_hub", "nlp2"),
    "dac": ("audiotools", "dac"),
    "encodec": ("encodec",),
    "funcodec": ("audiotools", "funasr", "funcodec", "nlp2"),
    "llmcodec": ("auv", "huggingface_hub", "nlp2"),
    "s3tokenizer": ("s3tokenizer",),
    "speech": ("nlp2", "speechtokenizer"),
    "spine": ("spine",),
    "sqcodec": ("nlp2", "sq_codec"),
    "unicodec": ("fairseq", "nlp2", "unicodec"),
    "wavtokenizer": ("huggingface_hub", "nlp2", "wavtokenizer", "yaml"),
}


def local_path(kind, base, filename):
    """Look up the same cache entry the wrapper would use, without downloading."""
    if kind == "hub":
        from huggingface_hub import try_to_load_from_cache
        result = try_to_load_from_cache(base, filename)
        # The hub can return a negative-cache sentinel instead of None.
        return Path(result) if isinstance(result, (str, Path)) else None
    xdg = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")).expanduser()
    roots = {
        "xdg": xdg,
        "home": Path.home(),
        "torch": Path(os.environ.get("TORCH_HOME", xdg / "torch")).expanduser(),
        "workdir": Path.cwd(),
        "package_root": Path(__file__).resolve().parents[1],
    }
    return roots[kind] / base / filename


def check_files(name, checked):
    if name.startswith("encodec_24k_"):
        kind, base = "torch", "hub/checkpoints"
        files = {check_encodec.CHECKPOINT: check_encodec.SHA256}
    elif name in WEIGHTS:
        kind, base, files = WEIGHTS[name]
    else:
        return []
    results = []
    for filename, digest in files.items():
        path = None
        try:
            path = local_path(kind, base, filename)
        except (ImportError, OSError, ValueError):
            status = "unknown"
        else:
            if path is None:
                status = "missing"
            else:
                # Hash shared checkpoints only once per invocation.
                key = (path, digest)
                if key not in checked:
                    checked[key] = check_encodec.weight_status(path, expected=digest)
                status = checked[key]
        results.append({"file": filename, "path": str(path) if path else None, "status": status})
    return results


def inspect_local(names):
    results = []
    checked = {}
    for name in names:
        family = name.split("_", 1)[0]
        modules = ("numpy", "torch", "torchaudio") + MODULES.get(family, ())
        missing = [m for m in modules if find_spec(m) is None]
        files = check_files(name, checked)
        states = {f["status"] for f in files}
        priority = ("invalid", "unreadable", "unknown", "missing", "verified")
        summary = next((s for s in priority if s in states), "unchecked")
        results.append({"name": name, "missing_modules": missing, "weights": summary, "files": files})
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prefix", nargs="?", default="", help="e.g. dac, encodec_24k, llmcodec")
    parser.add_argument("--check", action="store_true", help="check module names and hash known local weights")
    parser.add_argument("--json", action="store_true", help="emit a JSON array")
    args = parser.parse_args(argv)
    names = [name for name in list_codec() if name.startswith(args.prefix)]
    if not names:
        parser.error("no registered codec with this prefix")
    if not args.check:
        print(json.dumps(names, indent=2) if args.json else "\n".join(names))
        return 0
    rows = inspect_local(names)
    if args.json:
        print(json.dumps(rows, indent=2))
    else:
        for row in rows:
            print(row["name"])
            print("  weights:", row["weights"])
            if len(row["files"]) > 1:
                for item in row["files"]:
                    if item["status"] != "verified":
                        print("   ", item["file"], item["status"])
            if row["missing_modules"]:
                print("  missing modules:", ", ".join(row["missing_modules"]))
    return int(any(r["missing_modules"] or r["weights"] != "verified" for r in rows))


if __name__ == "__main__":
    raise SystemExit(main())
