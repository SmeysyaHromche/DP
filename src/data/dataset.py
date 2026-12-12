from pathlib import Path

class Dataset:

    def __init__(self, path:Path):
        assert path.is_dir()
        self.path = path
        speakers = [p.resolve() for p in path.iterdir() if p.is_dir()]
