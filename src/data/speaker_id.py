from pathlib import Path

class SpeakerSpeachId:

    def __init__(self, full_path):
        id = SpeakerSpeachId.extract_speaker_id_from_path(full_path)
        assert SpeakerSpeachId.check_speaker_id(id)
        self._id, self._session, self._audio = id.split("/")

    @property
    def id(self) -> str:
        return self._id

    @property
    def session(self) -> str:
        return self._session

    @property
    def audio(self) -> str:
        return self._audio

    def get(self) -> str:
        return f"{self._id}/{self._session}/{self._audio}"

    @staticmethod
    def check_speaker_id(id: str) -> bool:
        sub_ids = id.split("/")
        return len(sub_ids) == 3 and all(sub_ids)

    @staticmethod
    def extract_speaker_id_from_path(path: str | Path) -> str | None:
        sub_ids = Path(path).parts
        if len(sub_ids) < 3:
            return None
        return "/".join(sub_ids[-3:])