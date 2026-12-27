from pathlib import Path
from src.data import audio_utilisator
from src.model import BaseLineModel

import argparse
import pandas as pd

def arg_parse() -> tuple[Path, Path, Path, int, str]:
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

    parser.add_argument(
        "-g", "--gpu",
        type=str,
        default=None,
        help="ID of GPU device"
    )

    args = parser.parse_args()

    source = args.source
    target = args.target
    data = args.data
    n = args.n
    gpu = args.gpu

    if not source.is_file():
        parser.error(f"Source file does not exist: {source}")

    target.mkdir(parents=True, exist_ok=True)

    return source, target, data, n, gpu

def veri_one_to_one(
    df_source: pd.DataFrame, 
    path_to_data:Path, 
    n:int|None, 
    gpu:str|None
) -> pd.DataFrame:
    
    df_source = df_source if n is None else df_source.sample(n=n)
    
    device = gpu if gpu is not None else BaseLineModel.DEFAULT_MODEL_DEVICE
    
    model = BaseLineModel(model_device=device)
    
    scores = pd.DataFrame({
        "enroll": pd.Series(dtype="string"),
        "target": pd.Series(dtype="string"),
        "orig_score": pd.Series(dtype="float64"),
        "score": pd.Series(dtype="float64"),
        "status": pd.Series(dtype="int64"),
        "status_msg": pd.Series(dtype="string")
    })

    max_id_iteration = len(df_source)

    for actual_id_iteration, (_, row) in enumerate(df_source.iterrows(), start=1):
        print(
            f"\r{actual_id_iteration}/{max_id_iteration}",
            end="",
            flush=True
        )
        
        orig_score, enroll, target = row["label"], row["file1"], row["file2"]
        enroll = path_to_data / Path(enroll)
        target = path_to_data / Path(target)

        score, status = model.score_two_speakers(enroll, target)
        status_msg = model.get_msg_of_status(status)
        
        scores.loc[len(scores)] = [
            str(enroll), 
            str(target), 
            orig_score, 
            score, 
            status, 
            status_msg
        ]

    return scores

source, target, data, n, gpu = arg_parse()

veri_test2_list = audio_utilisator.read_source_txt(source)

print("Start verification ...", end="\n\n")

scores = veri_one_to_one(veri_test2_list, data, n, gpu)

print("\nVerification was completed successfully", end="\n\n")

target = target / Path("veri_one_to_one.csv")
scores.to_csv(target)
print(f"Output log: {str(target)}", end="\n\n")
