from pathlib import Path
from src.data import audio_utilisator, AudioSamples
from src.model import BaseLineModel

import argparse
import pandas as pd

def arg_parse() -> tuple[Path, Path, Path, int | None, str | None]:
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
    if not data.is_dir():
        parser.error(f"Dataset directory does not exist: {data}")
    
    target.mkdir(parents=True, exist_ok=True)

    return source, target, data, n, gpu

# TODO: orig indexes
def veri_one_to_mixed(
    df_source: pd.DataFrame,
    path_to_data: Path,
    n: int | None,
    gpu: str | None
) -> pd.DataFrame:

    df_source = df_source if n is None else df_source.sample(n=n)

    device = gpu if gpu is not None else BaseLineModel.DEFAULT_MODEL_DEVICE

    model = BaseLineModel(model_device=device)

    scores = []

    max_id_iteration = len(df_source)

    for actual_id_iteration, (_, row) in enumerate(df_source.iterrows(), start=1):
        print(f"\r{actual_id_iteration}/{max_id_iteration}", end="", flush=True)

        orig_score, enroll, target, mixed = row[["score", "enroll", "target", "mixed"]]

        enroll = path_to_data / Path(enroll)
        target = path_to_data / Path(target)
        mixed = Path(mixed)

        try:
            enroll_samples = AudioSamples.load(enroll)
            mixed_samples = AudioSamples.load(mixed)

        except Exception as err:
            score = BaseLineModel.ZERO_SCORE
            status = BaseLineModel.BASELINE_AUDIO_LOADING_ERROR
            status_msg = f"{type(err).__name__}: {err}"

        else:
            score, status = model.score_two_speakers_samples(enroll_samples, mixed_samples)

            status_msg = model.get_msg_of_status(status)

            if status == BaseLineModel.BASELINE_RUNTIME_FRAMEWORK_ERROR:
                status_msg = model.error_msg

        scores.append({
            "enroll": str(enroll),
            "target": str(target),
            "orig_score": orig_score,
            "mixed": str(mixed),
            "score": score,
            "status": status,
            "status_msg": status_msg
        })

    df = pd.DataFrame(
        scores,
        columns=[
            "enroll",
            "target",
            "orig_score",
            "mixed",
            "score",
            "status",
            "status_msg"
        ]
    )

    return df

def main():
    source, target, data, n, gpu = arg_parse()

    veri_test2_mixed = audio_utilisator.read_mixed_csv(source)

    print("Start verification ...", end="\n\n")

    scores = veri_one_to_mixed(veri_test2_mixed, data, n, gpu)

    print("\nVerification was completed successfully", end="\n\n")

    target = target / Path("veri_one_to_mixed.csv")
    scores.to_csv(target)
    print(f"Output log: {str(target)}", end="\n\n")

if __name__ == "__main__":
    main()
