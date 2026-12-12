"""Create a reproducible, source-only plugin archive plus templates and the ONNX weights."""

import hashlib
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "plugin"


def build():
    config = json.loads((SOURCE / "manifest.json").read_text("utf-8"))
    target = ROOT / "dist" / f"{config['file_name']}_v{config['version']}.okscript"
    target.parent.mkdir(exist_ok=True)
    paths = [
        SOURCE / name
        for name in ("manifest.json", "police_task.py", "patrol.svg", "NOTICE.md", "licenses/AGPL-3.0.txt")
    ]
    paths.extend(sorted((SOURCE / "patrol").rglob("*.py")))
    paths.extend(sorted((SOURCE / "patrol" / "assets").glob("*.png")))
    paths.append(SOURCE / "patrol/assets/yolov8n.onnx")
    with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_DEFLATED) as output:
        for path in paths:
            if not path.is_file() or path.is_symlink():
                raise ValueError(f"Invalid input {path}")
            name = path.relative_to(SOURCE).as_posix()
            data = path.read_bytes()
            if path.suffix in (".py", ".md", ".json", ".txt", ".svg"):
                data = data.replace(b"\r\n", b"\n")
            if path.suffix == ".py":
                compile(data, name, "exec")
            info = zipfile.ZipInfo(name)
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            output.writestr(info, data, compress_type=zipfile.ZIP_DEFLATED)
    with zipfile.ZipFile(target) as src:
        if src.testzip() or sum(f.file_size for f in src.infolist()) > 100 * 1024 * 1024:
            raise RuntimeError("Package is corrupt or exceeds the ok-script size limit")
    sha = hashlib.sha256(target.read_bytes()).hexdigest()
    target.with_suffix(".okscript.sha256").write_text(f"{sha}  {target.name}\n", encoding="ascii")
    print(target, target.stat().st_size, sha)
    return target


if __name__ == "__main__":
    build()
