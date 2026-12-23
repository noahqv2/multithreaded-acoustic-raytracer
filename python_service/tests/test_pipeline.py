"""Runs the real Rust binary; skipped until 'cargo build --release' was run."""

import json
import shutil

import numpy as np
import pytest

from python_service.convolution import filter_band
from python_service.paths import RUST_SERVICE_DIR
from python_service.rust_runner import run_rust, rust_binary

CONFIG = {
    "max_bounces": 1500,
    "min_pressure": 0.001,
    "mic_radius": 0.5,
    "mic_position": [8.0, 7.0, 6.0],
    "rays_to_cast": 20000,
    "speaker_position": [2.0, 3.0, 1.5],
    "wall_material": "concrete",
}


@pytest.fixture
def rust_dir(tmp_path):
    """A temporary Rust folder, so tests never touch the real config or output."""
    source = rust_binary(RUST_SERVICE_DIR)
    if not source.is_file():
        pytest.skip("Rust binary not built")
    target = rust_binary(tmp_path)
    target.parent.mkdir(parents=True)
    shutil.copy(source, target)
    return tmp_path


def run(rust_dir, **overrides):
    (rust_dir / "input_config.json").write_text(json.dumps(CONFIG | overrides))
    return run_rust(rust_dir)


def test_reverb_time_matches_sabine(rust_dir):
    ir_data = run(rust_dir)
    sample_rate = ir_data["metadata"]["sample_rate"]
    centers = ir_data["metadata"]["band_centers_hz"]
    band = centers.index(1000)

    start = np.round(np.array(ir_data["hits"]["delays_seconds"]) * sample_rate).astype(int)
    ir = np.bincount(start, weights=np.array(ir_data["hits"]["pressures"])[:, band])
    energy = filter_band(ir, band, centers, sample_rate) ** 2
    remaining = np.cumsum(energy[::-1])[::-1]
    decay_db = 10 * np.log10(remaining / remaining[0])
    # Time from -5 dB to -25 dB, extrapolated to the 60 dB of RT60
    rt60 = 3 * (np.argmax(decay_db < -25) - np.argmax(decay_db < -5)) / sample_rate

    # Built-in 10 m cube of concrete, absorption 0.03 at 1 kHz
    sabine = 0.161 * 10**3 / (6 * 10**2 * 0.03)
    assert rt60 == pytest.approx(sabine, rel=0.15)


def test_direct_sound_arrives_from_the_speaker(rust_dir):
    hits = run(rust_dir)["hits"]
    to_speaker = np.array(CONFIG["speaker_position"]) - CONFIG["mic_position"]
    distance = np.linalg.norm(to_speaker)
    direct = np.isclose(hits["delays_seconds"], distance / 343, atol=1e-5)
    assert direct.any()
    cosines = np.array(hits["directions"])[direct] @ to_speaker / distance
    np.testing.assert_allclose(cosines, 1.0, atol=1e-4)


def test_unknown_material_is_reported(rust_dir):
    with pytest.raises(RuntimeError, match="cardboard"):
        run(rust_dir, wall_material="cardboard")
