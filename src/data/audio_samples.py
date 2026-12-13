from __future__ import annotations
from pathlib import Path
from typing import List
from .speaker_id import SpeakerSpeachId
import numpy as np
import src.utils as u
import soundfile as sf

class AudioSamples:
    AUDIO_SUFFIX = ["wav"]

    def __init__(
            self, 
            data:np.ndarray, 
            sr:int, 
            path:str='', 
            id:SpeakerSpeachId|None=None,
            path_to_diarization_log:str='',
            diarization_log:dict[str, object]=None
        ):
        self.id = id
        self.path = path
        self.data = data
        self.path_to_diarization_log = path_to_diarization_log
        self.diarization_log = diarization_log
        self.sr = sr
        self.duration = self.data.shape[0] / self.sr
        self.pointer = 0

    def is_correct_not_empty_sample(self) -> bool:
        return self.data is not None and self.data.size > 0 and self.sr > 0

    def reset_pointer(self) -> None:
        self.pointer = 0

    def poiner_step(self, step:int) -> bool:
        new_pointer = self.pointer + step
        if new_pointer < self.data.shape[0]:
            self.pointer = new_pointer
            return True
        return False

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
            raise ValueError("Path to file is empty!")
        
        _path = Path(path_to_audio)
        if not _path.exists() or not _path.is_file():
            raise ValueError(f"Path {_path} dont exist")

        data, sr = sf.read(_path)

        return AudioSamples(data, sr, str(_path))

    @staticmethod
    def load_all_from_dir(path_to_dir:str) -> List[AudioSamples] | None:
        if u.is_empty_str(path_to_dir):
            return None
        
        _path = Path(path_to_dir)
        if not _path.exists() or not _path.is_dir():
            return None

        samples = []
        for path_to_file in _path.iterdir():
            if not path_to_file.is_file() or not AudioSamples.is_audio_file(path_to_file):
                continue
            
            audioSamples = AudioSamples.load(path_to_file)
            samples.append(audioSamples)

        return samples

    @staticmethod
    def load_all_from_list(l:List[Path|str]) -> List[AudioSamples] | None:
        samples = []
        for path_to_file in l:
            path_to_file = Path(path_to_file)
            if not path_to_file.is_file() or not AudioSamples.is_audio_file(path_to_file):
                continue
            
            audioSamples = AudioSamples.load(path_to_file)
            samples.append(audioSamples)
        
        return samples

    @staticmethod
    def is_audio_file(f:Path) -> bool:
        return f is not None and f.suffix.lstrip(".") in AudioSamples.AUDIO_SUFFIX 

    @staticmethod
    def get_dain(gain_db:float) -> float:
        return 10 ** (gain_db / 20)
        