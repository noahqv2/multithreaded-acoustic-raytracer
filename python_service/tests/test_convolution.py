import numpy as np
import pytest

from python_service.convolution import build_impulse_response, convolve, filter_band, remove_rumble
from python_service.hrtf import HRTFDatabase
from python_service.paths import DATA_DIR

SAMPLE_RATE = 44100
CENTERS = [125, 250, 500, 1000, 2000, 4000]


@pytest.fixture(scope="module")
def hrtf():
    return HRTFDatabase(DATA_DIR / "subject_003.sofa")


def ir_data(direction, pressures=(1.0,) * 6, delay=0.1):
    return {
        "metadata": {"sample_rate": SAMPLE_RATE, "band_centers_hz": CENTERS},
        "hits": {
            "delays_seconds": [delay],
            "pressures": [list(pressures)],
            "directions": [direction],
        },
    }


def ear_energy(hrtf, direction):
    return (build_impulse_response(ir_data(direction), hrtf) ** 2).sum(axis=0)


def test_source_on_the_left_is_louder_in_the_left_ear(hrtf):
    left, right = ear_energy(hrtf, [0.0, 1.0, 0.0])
    assert left > 2 * right


def test_source_on_the_right_is_louder_in_the_right_ear(hrtf):
    left, right = ear_energy(hrtf, [0.0, -1.0, 0.0])
    assert right > 2 * left


def test_damped_high_bands_remove_high_frequencies(hrtf):
    ir = build_impulse_response(ir_data([1.0, 0.0, 0.0], (1, 1, 1, 0, 0, 0)), hrtf)
    spectrum = np.abs(np.fft.rfft(ir[:, 0]))
    freqs = np.fft.rfftfreq(len(ir), 1 / SAMPLE_RATE)
    assert spectrum[freqs > 4000].max() < 0.02 * spectrum[freqs < 700].max()


def test_bands_add_up_to_the_input():
    impulse = np.zeros(20000)
    impulse[10000] = 1.0
    total = sum(filter_band(impulse, band, CENTERS, SAMPLE_RATE) for band in range(6))
    np.testing.assert_allclose(total, impulse, atol=1e-12)


def test_rumble_is_removed_and_audible_sound_kept():
    impulse = np.zeros(SAMPLE_RATE)
    impulse[100] = 1.0
    filtered = remove_rumble(impulse, SAMPLE_RATE)
    gain = np.abs(np.fft.rfft(filtered))  # one value per Hz
    assert gain[:5].max() < 0.05
    assert gain[80:].min() > 0.95
    assert not filtered[:100].any()


def test_no_hits_is_an_error(hrtf):
    empty = ir_data([1.0, 0.0, 0.0])
    empty["hits"] = {"delays_seconds": [], "pressures": [], "directions": []}
    with pytest.raises(ValueError, match="no ray"):
        build_impulse_response(empty, hrtf)


def test_impulse_reproduces_the_impulse_response():
    ir = np.zeros((100, 2))
    ir[10] = [0.8, 0.4]
    dry = np.zeros(50)
    dry[0] = 1.0
    np.testing.assert_allclose(convolve(dry, ir)[:100], ir, atol=1e-12)
