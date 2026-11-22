class SpeakerId:

    def __init__(self, full_path):
        assert SpeakerId.check_speaker_id(full_path)
        self._id, self._session, self._audio = full_path.split("/")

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