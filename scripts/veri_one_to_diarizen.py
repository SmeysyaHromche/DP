from pathlib import Path
from src.data import AudioSamples, audio_utilisator
from src.model import BaseLineModel, DiarizenModel

import argparse
import json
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
        "-l", "--log",
        type=Path,
        default=None,
        help="Path to save the diarizen files"
    )

    parser.add_argument(
        "-n",
        type=int,
        default=None,
        help="Number of verification from the source file"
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
    log = args.log
    n = args.n
    gpu = args.gpu

    if not source.is_file():
        parser.error(f"Source file does not exist: {source}")

    target.mkdir(parents=True, exist_ok=True)

    return source, target, data, log, n, gpu

# TODO: orig indexes
def veri_one_to_custom_diarization(
    df_source: pd.DataFrame,
    path_to_data: Path,
    path_to_diariz_logs: Path | str | None,
    n: int | None,
    gpu: str | None
) -> pd.DataFrame:

    df_source = df_source if n is None else df_source.sample(n=n)

    diarizen_model_device = gpu if gpu is not None else DiarizenModel.DEFAULT_MODEL_DEVICE
    veri_model_device = gpu if gpu is not None else BaseLineModel.DEFAULT_MODEL_DEVICE

    diarizen_model = DiarizenModel(model_device=diarizen_model_device)

    veri_model = BaseLineModel(model_device=veri_model_device)

    scores = pd.DataFrame({
        "enroll": pd.Series(dtype="string"),
        "mixed": pd.Series(dtype="string"),
        "orig_score": pd.Series(dtype="float64"),
        "speaker_with_max_score": pd.Series(dtype="string"),
        "max_score": pd.Series(dtype="float64"),
        "diarization_log": pd.Series(dtype="string"),
        "status": pd.Series(dtype="int64"),
        "status_msg": pd.Series(dtype="string")
    })

    path_to_diariz_logs = Path(path_to_diariz_logs) if path_to_diariz_logs is not None else None

    if path_to_diariz_logs is not None:
        path_to_diariz_logs.mkdir(parents=True, exist_ok=True)

    max_id_iteration = len(df_source)

    for actual_id_iteration, (_, row) in enumerate(df_source.iterrows(), start=1):
        print(
            f"\r{actual_id_iteration}/{max_id_iteration}",
            end="",
            flush=True
        )
        
        orig_score, enroll, mixed = row[["score", "enroll", "mixed"]]

        enroll = path_to_data / Path(enroll)
        mixed = Path(mixed)

        enroll_speach = AudioSamples.load(enroll)
        mixed_speach = AudioSamples.load(mixed)

        diarization_log = diarizen_model(mixed)

        path_to_diariz_log = None

        if path_to_diariz_logs is not None:
            path_to_diariz_log = path_to_diariz_logs / mixed.with_suffix(".json").name

            with path_to_diariz_log.open("w", encoding="utf-8") as f:
                json.dump(diarization_log, f, indent=4, ensure_ascii=False)

        cleaned_speach = audio_utilisator.clean_conversation_from_overleap(mixed_speach, diarization_log)

        speaches = audio_utilisator.split_conversation_by_speakers(cleaned_speach)

        max_score = BaseLineModel.NEG_INF_SCORE
        speaker_with_max_score = ""

        max_score_status = BaseLineModel.BASELINE_SPEAKER_NOT_FOUND
        max_score_status_msg = veri_model.get_msg_of_status(max_score_status)

        for speach in speaches:
            score, status = veri_model.score_two_speakers_samples(enroll_speach, speaches[speach])
            status_msg = veri_model.get_msg_of_status(status)

            if max_score < score and status == BaseLineModel.BASELINE_INFERENCE_OK:
                max_score = score
                speaker_with_max_score = speach
                max_score_status = status
                max_score_status_msg = status_msg

        if max_score == BaseLineModel.NEG_INF_SCORE:
            max_score = BaseLineModel.ZERO_SCORE

        scores.loc[len(scores)] = [
            str(enroll),
            str(mixed),
            orig_score,
            speaker_with_max_score,
            max_score,
            str(path_to_diariz_log)
            if path_to_diariz_log is not None
            else "",
            max_score_status,
            max_score_status_msg
        ]

    return scores

source, target, data, log, n, gpu = arg_parse()

veri_test2_mixed = audio_utilisator.read_mixed_csv(source)

print("Start verification ...", end="\n\n")


scores = veri_one_to_custom_diarization(veri_test2_mixed, data, log, n, gpu)

print("\nVerification was completed successfully", end="\n\n")

target = target / Path("veri_one_to_diarizen.csv")
scores.to_csv(target)
print(f"Output log: {str(target)}", end="\n\n")
