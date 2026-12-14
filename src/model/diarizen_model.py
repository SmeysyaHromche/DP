from diarizen.pipelines.inference import DiariZenPipeline
from pathlib import Path

class DiarizenModel:
    DEFAULT_PRETRAINED_ID = "BUT-FIT/diarizen-wavlm-large-s80-md"

    def __init__(self, pretrained_id:str=DEFAULT_PRETRAINED_ID):
        self.diar_pipeline = DiariZenPipeline.from_pretrained(pretrained_id)

    def __call__(self, path: Path | str) -> dict:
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
