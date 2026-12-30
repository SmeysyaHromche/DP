from src.data import audio_utilisator, AudioSamples
import math
import torch
import torch.nn.functional as F
import wespeaker

class BaseLineModel:
    DEFAULT_MODEL_LABEL = "english"
    DEFAULT_MODEL_DEVICE = "cpu"

    MIN_AUDIO_DURATION = 0.025

    BASELINE_INFERENCE_OK = 0
    BASELINE_AUDIO_IS_LESS_THEN_MIN_DURATION = 1
    BASELINE_SPEAKER_NOT_FOUND = 2
    BASELINE_RUNTIME_FRAMEWORK_ERROR = 3
    BASELINE_SPEAKER_EMBEDDING_IS_NOT_FOUND = 4
    BASELINE_AUDIO_LOADING_ERROR = 5
    BASELINE_DIARIZATION_LOG_LOADING_ERROR = 6

    ZERO_SCORE = 0.0
    ONE_SCORE = 1.0
    NEG_INF_SCORE = float("-inf")

    def __init__(self, model_label:str = DEFAULT_MODEL_LABEL, model_device:str = DEFAULT_MODEL_DEVICE):
        self.model = wespeaker.load_model(model_label)
        self.model.set_device(model_device)
        self.device = torch.device(model_device)

        self.error_msg = ""

    # TODO: Delete
    def score_two_speakers(self, path_to_audio_of_sp_a:str, path_to_audio_of_sp_b:str) -> tuple[float, int]:
        speaker_speach_a = AudioSamples.load(path_to_audio_of_sp_a)
        speaker_speach_b = AudioSamples.load(path_to_audio_of_sp_b)
        
        return self.score_two_speakers_samples(speaker_speach_a, speaker_speach_b)

    @torch.inference_mode()
    def score_two_speakers_samples(self, speaker_speach_a:AudioSamples, speaker_speach_b:AudioSamples) -> tuple[float, int]:
        try:
            self.error_msg = ""

            audio_utilisator.assert_check_two_samples(speaker_speach_a, speaker_speach_b)

            if not BaseLineModel.check_audio_duration(speaker_speach_a) or not BaseLineModel.check_audio_duration(speaker_speach_b):
                return self.ZERO_SCORE, self.BASELINE_AUDIO_IS_LESS_THEN_MIN_DURATION
            
            pcm_a = torch.from_numpy(speaker_speach_a.data).float().unsqueeze(0).to(self.device)
            emb_a = self.model.extract_embedding_from_pcm(pcm_a, speaker_speach_a.sr)

            pcm_b = torch.from_numpy(speaker_speach_b.data).float().unsqueeze(0).to(self.device)
            emb_b = self.model.extract_embedding_from_pcm(pcm_b, speaker_speach_b.sr)
            
            if emb_a is None or emb_b is None:
                return self.ZERO_SCORE, self.BASELINE_SPEAKER_EMBEDDING_IS_NOT_FOUND
            
            score =  F.cosine_similarity(emb_a, emb_b, dim=-1).item()

            if not math.isfinite(score):
                raise ValueError("Non-finite similarity score.")

            return score, self.BASELINE_INFERENCE_OK

        except Exception as err:
            self.error_msg = f"{type(err).__name__}: {err}"
            return self.ZERO_SCORE, self.BASELINE_RUNTIME_FRAMEWORK_ERROR

    @staticmethod
    def check_audio_duration(speaker_speach:AudioSamples) -> bool:
        duration = len(speaker_speach.data) / speaker_speach.sr
        return duration >= BaseLineModel.MIN_AUDIO_DURATION

    @staticmethod
    def get_msg_of_status(status: int) -> str:
        if status == BaseLineModel.BASELINE_INFERENCE_OK:
            return "OK."
        elif status == BaseLineModel.BASELINE_AUDIO_IS_LESS_THEN_MIN_DURATION:
            return f"Audio duration is shorter than the minimum required duration of {BaseLineModel.MIN_AUDIO_DURATION} seconds."
        elif status == BaseLineModel.BASELINE_SPEAKER_NOT_FOUND:
            return f"Speaker not found."
        elif status == BaseLineModel.BASELINE_RUNTIME_FRAMEWORK_ERROR:
            return "Runtime framework error."
        elif status == BaseLineModel.BASELINE_SPEAKER_EMBEDDING_IS_NOT_FOUND:
            return "Speaker embedding is not found."
        elif status == BaseLineModel.BASELINE_AUDIO_LOADING_ERROR:
            return "Audio loading error."
        elif status == BaseLineModel.BASELINE_DIARIZATION_LOG_LOADING_ERROR:
            return "Diarization log loading error."
        else:
            return f"Unknown status: {status}."