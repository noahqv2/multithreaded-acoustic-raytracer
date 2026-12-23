import argparse
import sys
from pathlib import Path

from python_service.convolution import build_impulse_response, convolve
from python_service.hrtf import HRTFDatabase
from python_service.obj_parser import export_room_geometry
from python_service.paths import DATA_DIR, RUST_SERVICE_DIR
from python_service.rust_runner import run_rust
from python_service.wav_handler import read_wav, write_wav


def run_pipeline(dry_path: Path, wet_path: Path, room_path: Path, rust_dir: Path) -> None:
    print(f"[1/4] Exporting room geometry from {room_path}")
    export_room_geometry(room_path, rust_dir / "room_geometry.json")

    print("[2/4] Tracing rays in Rust")
    ir_data = run_rust(rust_dir)
    metadata = ir_data["metadata"]
    print(f"      {metadata['rays_received']} hits, walls: {metadata['wall_material']}")

    print("[3/4] Applying room acoustics")
    dry = read_wav(dry_path, metadata["sample_rate"])
    ir = build_impulse_response(ir_data, HRTFDatabase(DATA_DIR / "subject_003.sofa"))

    print(f"[4/4] Writing {wet_path}")
    write_wav(wet_path, convolve(dry, ir), metadata["sample_rate"])


def main() -> None:
    parser = argparse.ArgumentParser(description="Adds simulated room acoustics to a WAV file.")
    parser.add_argument("--input", type=Path, default=DATA_DIR / "test_dry_audio.wav")
    parser.add_argument("--output", type=Path, default=DATA_DIR / "final_reverb_audio.wav")
    parser.add_argument("--room", type=Path, default=DATA_DIR / "room.obj")
    parser.add_argument("--rust-dir", type=Path, default=RUST_SERVICE_DIR)
    args = parser.parse_args()

    for path in (args.input, args.room):
        if not path.is_file():
            sys.exit(f"File not found: {path}")
    try:
        run_pipeline(args.input, args.output, args.room, args.rust_dir)
    except (OSError, RuntimeError, ValueError) as error:
        sys.exit(f"ERROR: {error}")


if __name__ == "__main__":
    main()
