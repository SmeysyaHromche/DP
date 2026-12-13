from pathlib import Path
from src.data import AudioSamples, ConversationConfig

import argparse
import pandas as pd
import random
import src.data.audio_utilisator as a_u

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
    ) -> pd.DataFrame:

    df = pd.DataFrame({
        "score": pd.Series(dtype="float64"),
        "enroll": pd.Series(dtype="string"),
        "target": pd.Series(dtype="string"),
        "mixed": pd.Series(dtype="string"),
        "diarization_log": pd.Series(dtype="string"),
    })

    for idx, (conversation, _, veri_test2_model) in enumerate(a_u.give_conv_from_vari_test2_txt(source, target, data, n, conv_config)):
        conversation.path = conversation.path.with_name(f"{idx}_{conversation.path.name}")
        conversation.path_to_diarization_log = conversation.path.with_name(f"{idx}_{conversation.path_to_diarization_log.name}")
        
        AudioSamples.write(conversation)
        a_u.save_diarization_log(conversation.diarization_log, conversation.path_to_diarization_log)
        df.loc[len(df)] = [
            veri_test2_model.score, 
            veri_test2_model.file1,
            veri_test2_model.file2,
            conversation.path,
            conversation.path_to_diarization_log
        ]

    return df


source, target, data, n = arg_parse()

print(f"Conversation config: \n{vars(conv_config)} ", end="\n\n")

print("Start generation of conversations from VeriTest2...")

df = create_conversations(source, target, data, n)
    
print("Generation was completed successfully", end="\n\n")

target = target / Path("mixing_log.csv")
df.to_csv(target)
print(f"Output log: {str(target)}", end="\n\n")