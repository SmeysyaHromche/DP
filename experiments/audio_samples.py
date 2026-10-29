from __future__ import annotations
from .conversation_config import ConversationConfig
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
import random
import utils as u
import soundfile as sf



class AudioSamples:
    def __init__(self, data:np.ndarray, sr:int, path:str=''):
        self.id = -1
        self.path = path
        self.data = data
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
            return None
        
        _path = Path(path_to_audio)
        if not _path.exists() or not _path.is_file():
            return None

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
            if not path_to_file.is_file() or not u.is_audio_file(path_to_file):
                continue
            audioSamples = AudioSamples.load(path_to_file)
            samples.append(audioSamples)

        return samples

    def generate_simulation_of_conversaion(
        speakers: List[AudioSamples], 
        path:str, 
        conv_config: ConversationConfig = ConversationConfig()
    ) -> Tuple[AudioSamples | None, List[Dict[str, object]]]:
        assert path
        assert conv_config
        AudioSamples.check_list_of_samples(speakers)

        if not speakers:
            return None, []
        sr = speakers[0].sr

        for id, speaker in enumerate(speakers):
            speaker.id = id
            speaker.reset_pointer()

        # (start_sample, audio)
        timeline = []

        actual_speaker = None
        successor_speaker = None

        current_time = 0

        while True:
            available_speakers = [sp for sp in speakers if sp.pointer < len(sp.data)]

            if not available_speakers:
                break

            if successor_speaker in available_speakers:
                actual_speaker = successor_speaker
            else:
                candidates = [sp for sp in available_speakers if sp is not actual_speaker]

                actual_speaker = random.choice(candidates if candidates else available_speakers)

            candidates = [sp for sp in available_speakers if sp is not actual_speaker]
            successor_speaker = random.choice(candidates) if candidates else None

            actual_speak_window_duration = int(
                random.lognormvariate(
                    mu=conv_config.speaker_duration_mu, 
                    sigma=conv_config.speaker_duration_sigma
                ) * sr
            )

            remaining = len(actual_speaker.data) - actual_speaker.pointer

            window_size = min(max(1, actual_speak_window_duration), remaining)

            start = actual_speaker.pointer
            end = start + window_size

            fragment = actual_speaker.data[start:end].copy()

            timeline.append((current_time, fragment, actual_speaker.id))

            actual_speaker.pointer = end

            fragment_end = current_time + window_size

            if successor_speaker is not None:

                if random.random() < conv_config.overleap_probability:

                    overlap_percent = random.uniform(
                        conv_config.overleap_percnet_start,
                        conv_config._overleap_percent_end
                    )

                    overlap_duration = int(window_size * overlap_percent)

                    #overlap_duration = min(overlap_duration, int(2 * sr))

                    current_time = (fragment_end - overlap_duration)

                else:  # or pause
                    pause_duration = int(
                        random.gammavariate(
                            alpha=conv_config.overleap_gammavariate_alpha, 
                            beta=conv_config.overleap_gammavariate_beta
                        ) * sr
                    )

                    current_time = fragment_end + pause_duration

            else:
                current_time = fragment_end

        if not timeline:
            return None, []

        total_length = max(start + len(fragment) for start, fragment, _ in timeline)

        result = np.zeros(total_length, dtype=np.float32)

        diarization = []
        for start, fragment, speaker_id in timeline:
            end = start + len(fragment)
            result[start:end] += fragment
            diarization.append({"start": start / sr, "end": end / sr, "speaker_id": speaker_id})

        peak = np.max(np.abs(result))
        if peak > 1.0:
            result /= peak

        return AudioSamples(data=result, sr=sr, path=path), diarization

        
    @staticmethod
    def concatenate_samples(samples:AudioSamples, path:str='') -> AudioSamples:
        AudioSamples.check_list_of_samples(samples)

        new_audio = np.concatenate([audioSamples.data for audioSamples in samples])
        new_audio_sr = samples[0].sr

        return AudioSamples(new_audio, new_audio_sr, path)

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
        
        AudioSamples.check_two_samples(audioSamples1, audioSamples2)

        new_audio_len = max(audioSamples1.data.shape[0], audioSamples2.data.shape[0])
        new_audio_sr = audioSamples1.sr

        arg1 = preprocess_arg(audioSamples1.data, new_audio_len)
        arg2 = preprocess_arg(audioSamples2.data, new_audio_len)
        new_data = arg1 + arg2

        # cleapping, data should be in [-1, 1]
        peak = np.max(np.abs(new_data))
        # TODO: chack make norm. always
        if peak > 1.0:
            new_data /= peak

        return AudioSamples(new_data, new_audio_sr, path)

    @staticmethod
    def check_two_samples(audioSamples1:AudioSamples, audioSamples2:AudioSamples) -> None:
        assert audioSamples1 is not None and audioSamples1.is_correct_not_empty_sample()
        assert audioSamples2 is not None and audioSamples2.is_correct_not_empty_sample()
        assert audioSamples1.sr == audioSamples2.sr

    @staticmethod
    def check_list_of_samples(samples:List[AudioSamples]) -> None:
        assert samples is not None

        cnt_of_speakers = len(samples)
        assert cnt_of_speakers >= 2

        for i, sp1 in enumerate(samples):
            for j, sp2 in enumerate(samples):
                if i == j:
                    continue
                AudioSamples.check_two_samples(sp1, sp2)
        

    @staticmethod
    def get_dain(gain_db:float) -> float:
        return 10 ** (gain_db / 20)
        