from pathlib import Path
from src.data import AudioSamples, ConversationConfig

import argparse
import pandas as pd
import random
import src.data.audio_utilisator as a_u

_conv_config = ConversationConfig(
    k_oponents=2,
    include_trg=False,

    overleap_probability=0.75,
    overleap_percnet_start=0.15,
    overleap_percent_end=0.45,

    overleap_gammavariate_alpha=2.0,
    overleap_gammavariate_beta=0.07,

    speaker_duration_mu=0.5,
    speaker_duration_sigma=0.65
)

conv_config = ConversationConfig(
    k_oponents=2,
    include_trg=False,

    overleap_probability=0.75,
    overleap_percnet_start=0.10,
    overleap_percent_end=0.30,
)

def arg_parse() -> tuple[Path, Path, int]:
    parser = argparse.ArgumentParser(description="File processing script")

    parser.add_argument(
        "-f", "--source",
        type=Path,
        required=True,
        help="Path to the source file"
    )

    parser.add_argument(
        "-t", "--target",
        type=Path,
        required=True,
        help="Path to the target directory"
    )

    parser.add_argument(
        "-d", "--data",
        type=Path,
        required=True,
        help="Path to the data directory"
    )

    parser.add_argument(
        "-n",
        type=int,
        default=None,
        help="Optional integer parameter"
    )

    args = parser.parse_args()

    source = args.source
    target = args.target
    data = args.data
    n = args.n

    if not source.is_file():
        parser.error(f"Source file does not exist: {source}")

    target.mkdir(parents=True, exist_ok=True)

    return source, target, data, n

def create_conversations(
        source:Path, 
        target:Path, 
        data:Path, 
        n:int|None
    ):

    for conversation, _ in a_u.give_conv_from_vari_test2_txt(source, target, data, n, conv_config):
        AudioSamples.write(conversation)
        print(f"save audio: {conversation.path}")
    
        a_u.save_diarization_log(conversation.diarization_log, conversation.path_to_diarization_log)
        print(f"save log of diarization: {conversation.path_to_diarization_log}")
    

if __name__ == "__main__":
    source, target, data, n = arg_parse()
    create_conversations(source, target, data, n)