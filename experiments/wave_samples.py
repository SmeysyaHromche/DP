from __future__ import annotations

import soundfile as sf
import numpy as np
import utils as u

from pathlib import Path
from typing import Tuple


class WaveSamples:
    def __init__(self, data:np.ndarray, sr:int, path:str=''):
        self.path = path
        self.data = data
        self.sr = sr

    def is_correct_not_empty_sample(self) -> bool:
        return self.data is not None and self.data.size > 0 and self.sr > 0

    def save(self, path:str='') -> None:
        _path = self.path if u.is_empty_str(path) else path
        WaveSamples.from_numpy_to_wav(_path, (self.data, self.sr))

    def apply_gaussian_noise(self, mean:float = 0.0, std:float = 0.01) -> WaveSamples:
        noise = np.random.normal(mean, std, self.data.shape[0])
        new_data = self.data + noise
        return WaveSamples(new_data, self.sr)

    def apply_random_gain(self) -> WaveSamples:
        gain_db = np.random.uniform(-6, 6)
        return self.apply_random_gain(gain_db)

    def apply_random_gain(self, gain_db:float) -> WaveSamples:
        gain = WaveSamples.get_dain(gain_db)
        new_data = self.data * gain
        new_data = np.clip(new_data, -1.0, 1.0)
        return WaveSamples(new_data, self.sr)
    
    @staticmethod
    def from_wav_to_numpy(path_to_wav:str) -> WaveSamples | None:
        if u.is_empty_str(path_to_wav):
            return None
        
        _path = Path(path_to_wav)
        if not _path.exists() or not _path.is_file():
            return None

        data, sr = sf.read(_path)

        return WaveSamples(data, sr, str(_path))

    @staticmethod
    def from_numpy_to_wav(path_to_wav:str, wave:Tuple[np.ndarray, int]) -> None:
        assert not u.is_empty_str(path_to_wav)
        assert wave is not None

        data, sr = wave
        sf.write(path_to_wav, data, sr)

    @staticmethod
    def join_to_samples(waveSamples1:WaveSamples, waveSamples2:WaveSamples) -> WaveSamples:
        def preprocess_arg(data:np.ndarray, expected_len:int):
            assert len(data.shape) == 1
            data_len = data.shape[0]
            assert data_len <= expected_len
            return data if data_len == expected_len else np.pad(data, (0, expected_len-data_len))
        
        assert waveSamples1 is not None and waveSamples1.is_correct_not_empty_sample()
        assert waveSamples2 is not None and waveSamples2.is_correct_not_empty_sample()
        assert waveSamples1.sr == waveSamples2.sr

        new_wav_len = max(waveSamples1.data.shape[0], waveSamples2.data.shape[0])
        new_wav_sr = waveSamples1.sr

        arg1 = preprocess_arg(waveSamples1.data, new_wav_len)
        arg2 = preprocess_arg(waveSamples2.data, new_wav_len)
        new_data = arg1 + arg2

        # cleapping, data should be in [-1, 1]
        peak = np.max(new_data)
        if peak > 1.0:
            new_data /= peak

        return WaveSamples(new_data, new_wav_sr)

    @staticmethod
    def get_dain(gain_db:float) -> float:
        return 10 ** (gain_db / 20)
        