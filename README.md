# Acoustic Ray Tracer

## Overview
This project implements a high-performance acoustic ray tracing system to simulate realistic sound propagation and room acoustics. 

By decoupling the physics simulation from the audio processing, the system utilizes massive multithreading in Rust to compute millions of sound paths, generating highly accurate Impulse Responses (IR). These responses are then processed by a Python-based Digital Signal Processing (DSP) pipeline to apply physically accurate reverberation to audio files.

---

## Architecture

### 1. Physics Engine (Rust)
- **Core Simulation:** Traces sound rays through a triangle mesh using Monte Carlo sampling.
- **Multithreading:** Uses **Rayon** for data-parallel execution across all CPU cores.
- **Materials:** `materials.json` is the single source for wall absorption. It is compiled into the binary, and every reflection damps each of its six frequency bands separately.
- **Data Export:** Writes all ray hits to `ir_output.json`.

### 2. Orchestration & DSP (Python)
- **Pipeline:** Converts the `.obj` room to `room_geometry.json`, runs the Rust binary and reads its hits.
- **Impulse Response:** Combines the frequency bands and places every hit in 3D using head-related transfer functions (HRTFs), giving stereo output for headphones. The listener faces +x.
- **Audio:** Mixes the dry WAV down to mono, resamples it if needed and convolves it with the impulse response (`scipy.signal.oaconvolve`).

### 3. Visualization
- A **Plotly** viewer draws the room, speaker, microphone and one ray path from `visualisation_data.json`.

---

## Usage

```sh
cd rust_service
cargo build --release

cd ../python_service
uv run python-service --input my_dry_audio.wav --output reverb.wav
uv run python -m python_service.visualizer
```

Without `--input`, the pipeline reads `python_service/data/test_dry_audio.wav`. If the Rust project is not the sibling folder, pass `--rust-dir` or set `RUST_SERVICE_DIR`.

Speaker, microphone, ray count and `wall_material` are set in `rust_service/input_config.json`.

Tests:

```sh
cd rust_service && cargo test
cd python_service && uv run pytest
```

---

## Output Format

`ir_output.json` is the contract between Rust and Python:

| Field | Meaning |
|---|---|
| `metadata.sample_rate` | Sample rate in Hz |
| `metadata.rays_cast`, `metadata.rays_received` | Number of rays and of hits |
| `metadata.wall_material` | Material name from the config |
| `metadata.band_centers_hz` | Center frequency of each band |
| `hits.delays_seconds` | Arrival time per hit |
| `hits.pressures` | One pressure per band, per hit |
| `hits.directions` | Unit vector from the microphone towards the sound, per hit |

---

## Project Structure
```text
.
├── merge_results.py            # Merges the results of several cluster nodes
├── run_cluster.sh              # Runs the engine on all cluster nodes
├── python_service/
│   ├── data/                   # Room model and HRTF measurements
│   ├── src/python_service/
│   │   ├── main.py             # Command line entry point and pipeline
│   │   ├── obj_parser.py       # .obj -> room_geometry.json
│   │   ├── rust_runner.py      # Runs the Rust binary
│   │   ├── hrtf.py             # HRTF lookup by direction
│   │   ├── convolution.py      # Impulse response and convolution
│   │   ├── wav_handler.py      # WAV reading and writing
│   │   ├── visualizer.py       # 3D ray path viewer
│   │   └── paths.py            # Default file locations
│   └── tests/
└── rust_service/
    ├── input_config.json       # Simulation parameters
    ├── materials.json          # Absorption per material and band
    └── src/
        ├── main.rs             # Setup and room geometry
        ├── simulation.rs       # Ray tracing loop
        ├── geometry.rs         # Intersection math
        ├── materials.rs        # Material lookup
        └── export.rs           # JSON output
```
