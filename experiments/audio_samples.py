from __future__ import annotations

import soundfile as sf
import numpy as np
import utils as u

from pathlib import Path


class AudioSamples:
    def __init__(self, data:np.ndarray, sr:int, path:str=''):
        self.path = path
        self.data = data
        self.sr = sr

    def is_correct_not_empty_sample(self) -> bool:
        return self.data is not None and self.data.size > 0 and self.sr > 0

    def save(self, path:str='') -> None:
        _path = self.path if u.is_empty_str(path) else path
        AudioSamples.write(_path, (self.data, self.sr))

    def apply_gaussian_noise(self, mean:float = 0.0, std:float = 0.01, path:str='') -> AudioSamples:
        noise = np.random.normal(mean, std, self.data.shape[0])
        new_data = self.data + noise
        return AudioSamples(new_data, self.sr, path)

    def apply_random_gain(self, path:str='') -> AudioSamples:
        gain_db = np.random.uniform(-6, 6)
        return self.apply_gain(gain_db, path)

    def apply_gain(self, gain_db:float, path:str='') -> AudioSamples:
        gain = AudioSamples.get_dain(gain_db)
        new_data = self.data * gain
        new_data = np.clip(new_data, -1.0, 1.0)
        return AudioSamples(new_data, self.sr, path)

    def reverse(self, path:str='') -> AudioSamples:
        new_data = self.data[::-1].copy()
        return AudioSamples(new_data, self.sr, path)

    def copy(self, path:str='') -> AudioSamples:
        return AudioSamples(self.data.copy(), self.sr, path)

    def write(self, path:str='') -> None:
        _path = path if not u.is_empty_str(path) else self.path
        
        assert not u.is_empty_str(_path)
        assert self.data is not None
        assert self.sr > 0

        sf.write(_path, self.data, self.sr)
    
    @staticmethod
    def load(path_to_audio:str) -> AudioSamples | None:
        if u.is_empty_str(path_to_audio):
            return None
        
        _path = Path(path_to_audio)
        if not _path.exists() or not _path.is_file():
            return None

        data, sr = sf.read(_path)

        return AudioSamples(data, sr, str(_path))

    @staticmethod
    def join_to_samples(audioSamples1:AudioSamples, audioSamples2:AudioSamples, path:str='', repeat_shorter:bool=False) -> AudioSamples:
        def preprocess_arg(data:np.ndarray, expected_len:int):
            assert len(data.shape) == 1
            data_len = data.shape[0]
            assert data_len <= expected_len

            if data_len == expected_len:
                return data
            
            missing_len = expected_len - data_len
            if repeat_shorter:
                repeats = (missing_len + data_len - 1) // data_len
                appendix = np.tile(data, repeats)[:missing_len]
                return np.concatenate((data, appendix))
            
            return np.pad(data, (0, missing_len))
        
        assert audioSamples1 is not None and audioSamples1.is_correct_not_empty_sample()
        assert audioSamples2 is not None and audioSamples2.is_correct_not_empty_sample()
        assert audioSamples1.sr == audioSamples2.sr

        new_audio_len = max(audioSamples1.data.shape[0], audioSamples2.data.shape[0])
        new_audio_sr = audioSamples1.sr

        arg1 = preprocess_arg(audioSamples1.data, new_audio_len)
        arg2 = preprocess_arg(audioSamples2.data, new_audio_len)
        new_data = arg1 + arg2

        # cleapping, data should be in [-1, 1]
        peak = np.max(np.abs(new_data))
        if peak > 1.0:
            new_data /= peak

        return AudioSamples(new_data, new_audio_sr, path)

    @staticmethod
    def get_dain(gain_db:float) -> float:
        return 10 ** (gain_db / 20)
        