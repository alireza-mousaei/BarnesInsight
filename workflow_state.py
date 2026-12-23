"""Shared overwrite decisions and small completion records for resumable stages."""
import hashlib
import json
from pathlib import Path

from output_files import atomic_output
from project_config import get_toolkit_version


def existing_action(existing, on_existing=None, *, label="Output files"):
    """Ask once per stage; a blank answer leaves the stage unchanged."""
    choices = {"y": "overwrite", "yes": "overwrite", "overwrite": "overwrite",
               "n": "skip", "no": "skip", "skip": "skip", "": "skip",
               "r": "resume", "resume": "resume"}
    if on_existing is not None and str(on_existing).lower() not in choices:
        raise ValueError("on_existing must be 'overwrite', 'skip', or 'resume'")
    if not existing:
        return "overwrite"
    if on_existing is not None:
        return choices[str(on_existing).lower()]
    while True:
        answer = input(f"{label} already exist. Overwrite? [y/N/r] "
                       "(y: overwrite, N: leave unchanged, r: resume): ").strip().lower()
        if answer in choices:
            return choices[answer]
        print("Please enter y, N, or r.")


def file_stamp(path):
    path = Path(path).expanduser().resolve()
    try:
        info = path.stat()
        return {"path": str(path), "size": info.st_size, "mtime_ns": info.st_mtime_ns}
    except FileNotFoundError:
        return {"path": str(path), "missing": True}


def signature(settings, sources):
    payload = {"toolkit_version": get_toolkit_version(), "settings": settings,
               "sources": [file_stamp(path) for path in sources]}
    data = json.dumps(payload, sort_keys=True, default=str, allow_nan=False).encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def read_record(path):
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def write_record(path, input_signature, outputs=(), *, complete=False, **extra):
    data = {"version": 1, "complete": complete, "signature": input_signature,
            "outputs": [file_stamp(path) for path in outputs], **extra,
            "toolkit_version": get_toolkit_version()}
    with atomic_output(path) as temporary:
        temporary.write_text(json.dumps(data, indent=2), encoding="utf-8")


def record_matches(path, input_signature, outputs):
    data = read_record(path)
    stamps = [file_stamp(path) for path in outputs]
    return (data.get("version") == 1 and data.get("complete") is True
            and data.get("toolkit_version") == get_toolkit_version()
            and data.get("signature") == input_signature
            and data.get("outputs") == stamps
            and all(stamp.get("size", 0) > 0 for stamp in stamps))


def recorded_outputs_intact(path, required=()):
    data = read_record(path)
    outputs = data.get("outputs", [])
    if not isinstance(outputs, list) or not all(isinstance(item, dict) and isinstance(item.get("path"), str)
                                               for item in outputs):
        return False
    if not {str(Path(p).resolve()) for p in required}.issubset({item["path"] for item in outputs}):
        return False
    return (data.get("version") == 1 and data.get("complete") is True and bool(outputs)
            and outputs == [file_stamp(item["path"]) for item in outputs if isinstance(item, dict) and "path" in item]
            and all(item.get("size", 0) > 0 for item in outputs))
