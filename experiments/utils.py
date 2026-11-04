from pathlib import Path
from typing import List, Dict
import json

DIR_FOR_RUNTIME_OUTPUT = '/home/xkukht01/Dev/DP/.data/output/'

PERSON_1_1_1 = "/home/xkukht01/Dev/DP/.data/wav/id10270/5r0dWxy17C8/00001.wav"
PERSON_1_1_2 = "/home/xkukht01/Dev/DP/.data/wav/id10270/5r0dWxy17C8/00002.wav"
PERSON_1_2_1 = "/home/xkukht01/Dev/DP/.data/wav/id10270/5sJomL_D0_g/00001.wav"

PERSON_2_1_1 = "/home/xkukht01/Dev/DP/.data/wav/id10302/_wzYMUt91gc/00001.wav"
PERSON_3_1_1 = "/home/xkukht01/Dev/DP/.data/wav/id10278/_a9CIdlTOr8/00001.wav"
PERSON_4_1_1 = "/home/xkukht01/Dev/DP/.data/wav/id10303/CEzOEV3DiU4/00001.wav"

STREET = ""
MUSIC = ""

AUDIO_SUFFIX = ["wav"]

def is_empty_str(s:str):
    return s is None or s == ''

def is_audio_file(f:Path) -> bool:
    return f is not None and f.suffix.lstrip(".") in AUDIO_SUFFIX 

def save_diarization(diarization: List[Dict[str, object]], path:Path):
    assert path
    assert diarization
    
    with open(path, mode="w", encoding="utf-8") as f:
        json.dump(diarization, f, indent=2)