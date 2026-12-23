from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly


def read_wav(wav_path: Path, sample_rate: int) -> np.ndarray:
    """Reads a WAV file as mono audio, resampled to `sample_rate`."""
    audio, original_rate = sf.read(wav_path, always_2d=True)
    # The speaker is a single point in the room, so stereo input is mixed down
    mono = audio.mean(axis=1)
    if original_rate == sample_rate:
        return mono
    divisor = gcd(sample_rate, original_rate)
    return resample_poly(mono, sample_rate // divisor, original_rate // divisor)


def write_wav(wav_path: Path, audio: np.ndarray, sample_rate: int) -> None:
    """Writes a WAV file, scaling the audio down only if it would clip."""
    peak = np.max(np.abs(audio))
    if peak > 1.0:
        audio = audio / peak
    sf.write(wav_path, audio, sample_rate)
