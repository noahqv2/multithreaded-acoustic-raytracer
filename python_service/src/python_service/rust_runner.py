import json
import subprocess
import sys
from pathlib import Path


def rust_binary(rust_dir: Path) -> Path:
    name = "rust_service.exe" if sys.platform == "win32" else "rust_service"
    return rust_dir / "target" / "release" / name


def run_rust(rust_dir: Path) -> dict:
    """Runs the ray tracer in `rust_dir` and returns the parsed ir_output.json."""
    binary = rust_binary(rust_dir)
    if not binary.is_file():
        raise FileNotFoundError(
            f"Rust binary not found: {binary} (run 'cargo build --release' in {rust_dir})"
        )

    # Remove stale output so results from a previous run are never loaded
    output_file = rust_dir / "ir_output.json"
    output_file.unlink(missing_ok=True)

    result = subprocess.run([str(binary)], cwd=rust_dir, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(
            f"Rust binary failed (code {result.returncode}):\n{result.stderr or result.stdout}"
        )

    return json.loads(output_file.read_text(encoding="utf-8"))
