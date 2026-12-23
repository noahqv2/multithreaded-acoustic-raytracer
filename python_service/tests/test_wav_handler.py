import numpy as np
import soundfile as sf

from python_service.wav_handler import read_wav, write_wav


def test_stereo_48k_becomes_mono_44k(tmp_path):
    path = tmp_path / "in.wav"
    sf.write(path, np.zeros((48000, 2)), 48000)
    assert read_wav(path, 44100).shape == (44100,)


def test_only_loud_audio_is_scaled(tmp_path):
    path = tmp_path / "out.wav"
    write_wav(path, np.array([0.0, 0.5]), 44100)
    assert abs(sf.read(path)[0].max() - 0.5) < 1e-3
    write_wav(path, np.array([0.0, 4.0]), 44100)
    assert abs(sf.read(path)[0].max() - 1.0) < 1e-3
