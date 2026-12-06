"""Read an explicit producer artifact contract without normalizing its status."""
import hashlib
import json
from pathlib import Path


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        while block := handle.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


def collect_result(output_root, artifact_name, *, expected_status, exit_code, source_root):
    if type(exit_code) is not int or exit_code != 0:
        raise ValueError('producer must have an actual zero exit code')
    output_root = Path(output_root)
    if output_root.is_symlink() or not output_root.is_dir():
        raise ValueError('producer output root must be a real directory')
    if not isinstance(artifact_name, str) or Path(artifact_name).name != artifact_name or artifact_name in ('.', '..', ''):
        raise ValueError('declare a direct artifact filename, not a directory or escape')
    path = output_root / artifact_name
    if path.is_symlink() or not path.is_file() or path.resolve().parent != output_root.resolve():
        raise ValueError('declared result must be a direct regular JSON file')
    before = path.stat()
    with path.open('rb') as handle:
        raw = handle.read((4 << 20) + 1)
    if len(raw) > 4 << 20:
        raise ValueError('CPU stage JSON exceeds4MiB budget')
    result = json.loads(raw)
    if result.get('status') != expected_status:
        raise ValueError('producer terminal status differs from explicit contract')
    source_root = Path(source_root).resolve()
    pins = result.get('source_pins')
    if not isinstance(pins, dict) or not pins:
        raise ValueError('producer source pins required')
    for name, digest in pins.items():
        source = (source_root / name).resolve()
        if not source.is_relative_to(source_root) or sha(source) != digest:
            raise ValueError('producer source identity mismatch')
    after = path.stat()
    identity = lambda stat: (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
    if identity(before) != identity(after):
        raise ValueError('producer result changed during collection')
    return result, hashlib.sha256(raw).hexdigest()
