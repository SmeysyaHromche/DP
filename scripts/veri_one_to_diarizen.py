from pathlib import Path
from src.data import AudioSamples, audio_utilisator
from src.model import BaseLineModel, DiarizenModel

import argparse
import json
import pandas as pd

def arg_parse() -> tuple[Path, Path, Path, Path | None, int | None, str | None]:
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
    if not data.is_dir():
        parser.error(f"Dataset directory does not exist: {data}")

    target.mkdir(parents=True, exist_ok=True)

    return source, target, data, log, n, gpu


def get_score(
    enroll,
    mixed,
    orig_score,
    speaker_with_max_score,
    max_score,
    successful_comparisons,
    failed_comparisons,
    path_to_diariz_log,
    diarizen_status,
    diarizen_status_msg,
    max_score_status,
    max_score_status_msg,
) -> dict[str, object]:

    return {
        "enroll": str(enroll),
        "mixed": str(mixed),
        "orig_score": orig_score,
        "speaker_with_max_score": speaker_with_max_score,
        "max_score": (
            BaseLineModel.ZERO_SCORE
            if max_score == BaseLineModel.NEG_INF_SCORE
            else max_score
        ),
        "successful_comparisons": successful_comparisons,
        "failed_comparisons": failed_comparisons,
        "diarization_log": (
            str(path_to_diariz_log)
            if path_to_diariz_log is not None
            else ""
        ),
        "diarizen_status": diarizen_status,
        "diarizen_status_msg": diarizen_status_msg,
        "verify_status": max_score_status,
        "verify_status_msg": max_score_status_msg,
    }

# TODO: orig indexesdef 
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

    scores = []

    path_to_diariz_logs = Path(path_to_diariz_logs) if path_to_diariz_logs is not None else None

    if path_to_diariz_logs is not None:
        path_to_diariz_logs.mkdir(parents=True, exist_ok=True)

    max_id_iteration = len(df_source)

    for actual_id_iteration, (_, row) in enumerate(df_source.iterrows(), start=1):
        print(f"\r{actual_id_iteration}/{max_id_iteration}", end="", flush=True)

        orig_score, enroll, mixed = row[["score", "enroll", "mixed"]]

        enroll = path_to_data / Path(enroll)
        mixed = Path(mixed)

        max_score = BaseLineModel.NEG_INF_SCORE
        speaker_with_max_score = ""

        max_score_status = BaseLineModel.BASELINE_SPEAKER_NOT_FOUND
        max_score_status_msg = veri_model.get_msg_of_status(max_score_status)

        successful_comparisons = 0
        failed_comparisons = 0

        path_to_diariz_log = None

        try:
            enroll_speach = AudioSamples.load(enroll)
            mixed_speach = AudioSamples.load(mixed)

        except Exception as err:
            diarizen_status = DiarizenModel.DIARIZEN_INFERENCE_NOT_PERFORMED
            diarizen_status_msg = DiarizenModel.get_msg_of_status(diarizen_status)

            max_score_status = BaseLineModel.BASELINE_AUDIO_LOADING_ERROR
            max_score_status_msg = f"{type(err).__name__}: {err}"

        else:
            diarization_log, diarizen_status = diarizen_model(mixed)

            diarizen_status_msg = DiarizenModel.get_msg_of_status(diarizen_status)

            if diarizen_status == DiarizenModel.DIARIZEN_RUNTIME_FRAMEWORK_ERROR:
                diarizen_status_msg = diarizen_model.error_msg

            if diarizen_status == DiarizenModel.DIARIZEN_INFERENCE_OK:

                if path_to_diariz_logs is not None:
                    path_to_diariz_log = (path_to_diariz_logs / mixed.with_suffix(".json").name)

                    with path_to_diariz_log.open("w", encoding="utf-8") as f:
                        json.dump(diarization_log, f, indent=4, ensure_ascii=False)

                speaches = audio_utilisator.split_conversation_by_speakers(mixed_speach, diarization_log)

                for speach in speaches:
                    score, status = veri_model.score_two_speakers_samples(enroll_speach, speaches[speach])

                    status_msg = veri_model.get_msg_of_status(status)

                    if status == BaseLineModel.BASELINE_RUNTIME_FRAMEWORK_ERROR:
                        status_msg = veri_model.error_msg

                    if status == BaseLineModel.BASELINE_INFERENCE_OK:
                        successful_comparisons += 1

                        if max_score < score:
                            max_score = score
                            speaker_with_max_score = speach
                            max_score_status = status
                            max_score_status_msg = status_msg

                    else:
                        failed_comparisons += 1

                        if successful_comparisons == 0 and failed_comparisons == 1:
                            max_score_status = status
                            max_score_status_msg = status_msg

        scores.append(
            get_score(
                enroll,
                mixed,
                orig_score,
                speaker_with_max_score,
                max_score,
                successful_comparisons,
                failed_comparisons,
                path_to_diariz_log,
                diarizen_status,
                diarizen_status_msg,
                max_score_status,
                max_score_status_msg,
            )
        )

    df = pd.DataFrame(
        scores,
        columns=[
            "enroll",
            "mixed",
            "orig_score",
            "speaker_with_max_score",
            "max_score",
            "successful_comparisons",
            "failed_comparisons",
            "diarization_log",
            "diarizen_status",
            "diarizen_status_msg",
            "verify_status",
            "verify_status_msg"
        ]
    )
    return df

def main():
    source, target, data, log, n, gpu = arg_parse()

    veri_test2_mixed = audio_utilisator.read_mixed_csv(source)

    print("Start verification ...", end="\n\n")


    scores = veri_one_to_custom_diarization(veri_test2_mixed, data, log, n, gpu)

    print("\nVerification was completed successfully", end="\n\n")

    target = target / Path("veri_one_to_diarizen.csv")
    scores.to_csv(target)
    print(f"Output log: {str(target)}", end="\n\n")

if __name__ == "__main__":
    main()