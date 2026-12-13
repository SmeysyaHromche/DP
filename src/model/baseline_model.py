from src.data import audio_utilisator, AudioSamples
import wespeaker
import torch
import torch.nn.functional as F

class BaseLineModel:
    DEFAULT_MODEL_LABEL = "english"
    DEFAULT_MODEL_DEVICE = "cpu"

    def __init__(self, model_label:str = DEFAULT_MODEL_LABEL, model_device:str = DEFAULT_MODEL_DEVICE):
        self.model = wespeaker.load_model(model_label)
        self.model.set_device(model_device)

    def score_two_speakers(self, path_to_emb_of_sp_a:str, path_to_emb_of_sp_b:str) -> float:
        emb_a = self.model.extract_embedding(path_to_emb_of_sp_a)
        emb_b = self.model.extract_embedding(path_to_emb_of_sp_b)

        return F.cosine_similarity(emb_a, emb_b, dim=-1).item()


    def score_two_speakers_samples(self, speaker_speach_a:AudioSamples, speaker_speach_b:AudioSamples) -> float:
        audio_utilisator.assert_check_two_samples(speaker_speach_a, speaker_speach_b)

        pcm_a = torch.from_numpy(speaker_speach_a.data).float().unsqueeze(0)
        emb_a = self.model.extract_embedding_from_pcm(pcm_a, speaker_speach_a.sr)

        pcm_b = torch.from_numpy(speaker_speach_b.data).float().unsqueeze(0)
        emb_b = self.model.extract_embedding_from_pcm(pcm_b, speaker_speach_b.sr)

        return F.cosine_similarity(emb_a, emb_b, dim=-1).item()