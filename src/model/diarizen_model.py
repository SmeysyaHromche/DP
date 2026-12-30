from diarizen.pipelines.inference import DiariZenPipeline
from pathlib import Path
from contextlib import redirect_stdout, redirect_stderr
import os
import torch

class DiarizenModel:
    DEFAULT_PRETRAINED_ID = "BUT-FIT/diarizen-wavlm-base-s80-md"
    DEFAULT_MODEL_DEVICE = "cpu"

    DIARIZEN_INFERENCE_OK = 0
    DIARIZEN_RUNTIME_FRAMEWORK_ERROR = 1
    DIARIZEN_NO_SPEECH_DETECTED = 2
    DIARIZEN_INFERENCE_NOT_PERFORMED = 3

    def __init__(self, pretrained_id:str=DEFAULT_PRETRAINED_ID, model_device:str=DEFAULT_MODEL_DEVICE):
        device = torch.device(model_device)

        self.diar_pipeline = DiariZenPipeline.from_pretrained(pretrained_id)

        self.diar_pipeline.to(device)

        self.error_msg = ""
        
    def __call__(
        self,
        path: Path | str,
        silent: bool = True,
    ) -> tuple[dict, int]:
        try:
            self.error_msg = ""

            if silent:
                with open(os.devnull, "w") as f:
                    with redirect_stdout(f), redirect_stderr(f):
                        result = self.diar_pipeline(str(path))
            else:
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

            diarization_log = {
                "speakers": [
                    str(speaker) for speaker in result.labels()
                ],
                "diarization": diarization,
            }

            if not diarization:
                return diarization_log, self.DIARIZEN_NO_SPEECH_DETECTED,
        
            return diarization_log, self.DIARIZEN_INFERENCE_OK

        except Exception as exc:
            self.error_msg = f"{type(exc).__name__}: {exc}"
            return {}, self.DIARIZEN_RUNTIME_FRAMEWORK_ERROR

    @staticmethod
    def get_msg_of_status(status: int) -> str:
        if status == DiarizenModel.DIARIZEN_INFERENCE_OK:
            return "OK."
        elif status == DiarizenModel.DIARIZEN_RUNTIME_FRAMEWORK_ERROR:
            return "Runtime framework error."
        elif status == DiarizenModel.DIARIZEN_NO_SPEECH_DETECTED:
            return "No speech detected."
        elif status == DiarizenModel.DIARIZEN_INFERENCE_NOT_PERFORMED:
            return "Inference was not performed."
        else:
            return f"Unknown status: {status}."