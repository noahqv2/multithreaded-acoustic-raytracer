import os
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parents[2] / "data"

# Set RUST_SERVICE_DIR when the Rust project is not the sibling folder.
RUST_SERVICE_DIR = Path(
    os.environ.get("RUST_SERVICE_DIR", DATA_DIR.parents[1] / "rust_service")
)
