from diarizen.pipelines.inference import DiariZenPipeline
from pathlib import Path
from contextlib import redirect_stdout, redirect_stderr
import os
import torch

class DiarizenModel:
    DEFAULT_PRETRAINED_ID = "BUT-FIT/diarizen-wavlm-base-s80-md"
    DEFAULT_MODEL_DEVICE = "cpu"

    def __init__(self, pretrained_id:str=DEFAULT_PRETRAINED_ID, model_device:str=DEFAULT_MODEL_DEVICE):
        device = torch.device(model_device)

        self.diar_pipeline = DiariZenPipeline.from_pretrained(pretrained_id)

        self.diar_pipeline.to(device)
        
    def __call__(self, path: Path | str) -> dict:
        with open(os.devnull, "w") as f:
            with redirect_stdout(f), redirect_stderr(f):
                result = self.diar_pipeline(str(path))

        diarization = [
            {
                "start": float(turn.start),
                "end": float(turn.end),
                "speaker_id": str(speaker),
            }
            for turn, _, speaker in result.itertracks(yield_label=True)
        ]

        diarization.sort(key=lambda x: (x["start"], x["end"]))

        return {
            "speakers": [str(speaker) for speaker in result.labels()],
            "diarization": diarization,
        }
