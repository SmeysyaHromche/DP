from torch import Tensor
import wespeaker
import torch.nn.functional as F
import utils as u

class BaseLineModel:
    DEFAULT_MODEL_LABEL = "english"
    DEFAULT_MODEL_DEVICE = "cpu"

    def __init__(self, model_label:str = DEFAULT_MODEL_LABEL, model_device:str = DEFAULT_MODEL_DEVICE):
        self.model = wespeaker.load_model(model_label)
        self.model.set_device(model_device)

    def score_two_speakers(self, path_to_emb_of_sp_a:str, path_to_emb_of_sp_b:str) -> Tensor:
        assert not u.is_empty_str(path_to_emb_of_sp_a)
        assert not u.is_empty_str(path_to_emb_of_sp_b)

        emb_a = self.model.extract_embedding(path_to_emb_of_sp_a)
        emb_b = self.model.extract_embedding(path_to_emb_of_sp_b)

        return F.cosine_similarity(emb_a, emb_b, dim=0).item()