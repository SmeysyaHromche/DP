from pathlib import Path
import sys

VERI_TEST2 = "/home/xkukht01/Dev/DP/doc/veri_test2.txt"


DIR_FOR_SOURCING_DATA = "/home/xkukht01/Dev/DP/.data/wav"
DIR_FOR_RUNTIME_OUTPUT = '/home/xkukht01/Dev/DP/.data/output/'

PERSON_1_1_1 = "/home/xkukht01/Dev/DP/.data/wav/id10270/5r0dWxy17C8/00001.wav"
PERSON_1_1_2 = "/home/xkukht01/Dev/DP/.data/wav/id10270/5r0dWxy17C8/00002.wav"
PERSON_1_2_1 = "/home/xkukht01/Dev/DP/.data/wav/id10270/5sJomL_D0_g/00001.wav"

PERSON_2_1_1 = "/home/xkukht01/Dev/DP/.data/wav/id10302/_wzYMUt91gc/00001.wav"
PERSON_3_1_1 = "/home/xkukht01/Dev/DP/.data/wav/id10278/_a9CIdlTOr8/00001.wav"
PERSON_4_1_1 = "/home/xkukht01/Dev/DP/.data/wav/id10303/CEzOEV3DiU4/00001.wav"

STREET = ""
MUSIC = ""

def is_empty_str(s:str):
    return s is None or s == ''

def preload_src():
    project_root = Path.cwd().resolve().parent
    sys.path.insert(0, str(project_root))
