from src.data import audio_utilisator, AudioSamples
import wespeaker
import torch
import torch.nn.functional as F

class BaseLineModel:
    DEFAULT_MODEL_LABEL = "english"
    DEFAULT_MODEL_DEVICE = "cpu"

    MIN_AUDIO_DURATION = 0.025

    BASELINE_INFERENCE_OK = 0
    BASELINE_AUDIO_IS_LESS_THEN_MIN_DURATION = 1
    BASELINE_SPEAKER_NOT_FOUND = 2

    ZERO_SCORE = 0.0
    ONE_SCORE = 1.0
    NEG_INF_SCORE = float("-inf")

    def __init__(self, model_label:str = DEFAULT_MODEL_LABEL, model_device:str = DEFAULT_MODEL_DEVICE):
        self.model = wespeaker.load_model(model_label)
        self.model.set_device(model_device)
        self.device = torch.device(model_device)

    def score_two_speakers(self, path_to_audio_of_sp_a:str, path_to_audio_of_sp_b:str) -> tuple[float, int]:
        speaker_speach_a = AudioSamples.load(path_to_audio_of_sp_a)
        speaker_speach_b = AudioSamples.load(path_to_audio_of_sp_b)
        
        return self.score_two_speakers_samples(speaker_speach_a, speaker_speach_b)


    def score_two_speakers_samples(self, speaker_speach_a:AudioSamples, speaker_speach_b:AudioSamples) -> tuple[float, int]:
        audio_utilisator.assert_check_two_samples(speaker_speach_a, speaker_speach_b)

        if not BaseLineModel.check_audio_duration(speaker_speach_a) or not BaseLineModel.check_audio_duration(speaker_speach_b):
            return self.ZERO_SCORE, self.BASELINE_AUDIO_IS_LESS_THEN_MIN_DURATION
        
        pcm_a = torch.from_numpy(speaker_speach_a.data).float().unsqueeze(0).to(self.device)
        emb_a = self.model.extract_embedding_from_pcm(pcm_a, speaker_speach_a.sr)

        pcm_b = torch.from_numpy(speaker_speach_b.data).float().unsqueeze(0).to(self.device)
        emb_b = self.model.extract_embedding_from_pcm(pcm_b, speaker_speach_b.sr)

        return F.cosine_similarity(emb_a, emb_b, dim=-1).item(), self.BASELINE_INFERENCE_OK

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
        else:
            return f"Unknown status: {status}."