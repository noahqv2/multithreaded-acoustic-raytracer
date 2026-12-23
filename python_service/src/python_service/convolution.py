"""Turns the ray hits from the Rust engine into stereo reverb for headphones.

The listener faces +x, with +y to the left and +z up.
"""

import numpy as np
from scipy import signal

from python_service.hrtf import HRTFDatabase


def filter_band(audio: np.ndarray, band: int, centers: list[float], sample_rate: int) -> np.ndarray:
    """Keeps one frequency band, as the difference of two lowpass filters.

    The outer bands are open-ended, so all bands add up to exactly the input.
    """
    def lowpass(edge: int) -> np.ndarray:
        cutoff = (centers[edge] * centers[edge + 1]) ** 0.5
        sos = signal.butter(4, cutoff, fs=sample_rate, output="sos")
        return signal.sosfiltfilt(sos, audio, axis=0, padtype=None)

    upper = audio if band == len(centers) - 1 else lowpass(band)
    return upper if band == 0 else upper - lowpass(band - 1)


def remove_rumble(ir: np.ndarray, sample_rate: int) -> np.ndarray:
    """Cuts frequencies below 25 Hz.

    Every hit has a positive pressure, so they add up to a slow offset that
    real sound does not have. The filter is causal, so it adds no sound
    before the direct sound.
    """
    sos = signal.butter(2, 25, btype="highpass", fs=sample_rate, output="sos")
    return signal.sosfilt(sos, ir, axis=0)


def build_impulse_response(ir_data: dict, hrtf: HRTFDatabase) -> np.ndarray:
    """Sums the head-related response of every hit. Returns shape (samples, 2 ears)."""
    metadata, hits = ir_data["metadata"], ir_data["hits"]
    sample_rate, centers = metadata["sample_rate"], metadata["band_centers_hz"]
    if sample_rate != hrtf.sample_rate:
        raise ValueError(f"IR has {sample_rate} Hz but the HRTF has {hrtf.sample_rate} Hz")

    delays = np.asarray(hits["delays_seconds"])
    if delays.size == 0:
        raise ValueError("no ray reached the microphone - cast more rays or enlarge mic_radius")
    pressures = np.asarray(hits["pressures"])  # (hits, bands)
    nearest = hrtf.nearest_indices(np.asarray(hits["directions"]))

    start = np.round(delays * sample_rate).astype(np.int64)
    taps = hrtf.hrirs.shape[2]
    ir = np.zeros((start.max() + taps, 2))
    for band in range(len(centers)):
        band_ir = np.zeros_like(ir)
        for ear in range(2):
            # Loop over the few HRIR taps, not over the many hits
            for tap in range(taps):
                weights = pressures[:, band] * hrtf.hrirs[nearest, ear, tap]
                summed = np.bincount(start, weights=weights)
                band_ir[tap:tap + summed.size, ear] += summed
        ir += filter_band(band_ir, band, centers, sample_rate)
    return remove_rumble(ir, sample_rate)


def convolve(dry: np.ndarray, ir: np.ndarray) -> np.ndarray:
    """Applies a (samples, ears) impulse response to mono audio."""
    return signal.oaconvolve(dry[:, np.newaxis], ir, mode="full", axes=0)
