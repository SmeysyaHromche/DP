from pathlib import Path
from src.data import AudioSamples, audio_utilisator, SpeakerSpeachId
from src.model import BaseLineModel

import argparse
import pandas as pd
import json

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
def veri_one_to_many(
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

        orig_score, enroll, target, mixed, path_to_diarization_log = row[["score", "enroll", "target", "mixed", "diarization_log"]]

        enroll = path_to_data / Path(enroll)
        target = path_to_data / Path(target)
        mixed = Path(mixed)
        path_to_diarization_log = Path(path_to_diarization_log)

        target_speach_id = SpeakerSpeachId(target)

        max_score = BaseLineModel.NEG_INF_SCORE
        speaker_with_max_score = ""
        target_speaker_score = BaseLineModel.ZERO_SCORE

        max_score_status = BaseLineModel.BASELINE_SPEAKER_NOT_FOUND
        max_score_status_msg = model.get_msg_of_status(max_score_status)

        target_speaker_status = BaseLineModel.BASELINE_SPEAKER_NOT_FOUND
        target_speaker_status_msg = model.get_msg_of_status(target_speaker_status)

        successful_comparisons = 0
        failed_comparisons = 0

        loading_error_status = BaseLineModel.BASELINE_AUDIO_LOADING_ERROR

        try:
            enroll_speach = AudioSamples.load(enroll)

            loading_error_status = BaseLineModel.BASELINE_DIARIZATION_LOG_LOADING_ERROR

            with open(path_to_diarization_log, "r", encoding="utf-8") as f:
                diarization_log = json.load(f)

            speaches = diarization_log["speakers"]

            if not isinstance(speaches, (list, dict)):
                raise ValueError("Invalid speakers format in diarization log")

        except Exception as err:
            status_msg = f"{type(err).__name__}: {err}"

            max_score_status = loading_error_status
            max_score_status_msg = status_msg

            target_speaker_status = loading_error_status
            target_speaker_status_msg = status_msg

        else:
            for speach_id in speaches:

                try:
                    speach_path = path_to_data / Path(speach_id)
                    speach = AudioSamples.load(speach_path)

                except Exception as err:
                    score = BaseLineModel.ZERO_SCORE
                    status = BaseLineModel.BASELINE_AUDIO_LOADING_ERROR
                    status_msg = f"{type(err).__name__}: {err}"

                else:
                    score, status = model.score_two_speakers_samples(enroll_speach, speach)

                    status_msg = model.get_msg_of_status(status)

                    if status == BaseLineModel.BASELINE_RUNTIME_FRAMEWORK_ERROR:
                        status_msg = model.error_msg

                if status == BaseLineModel.BASELINE_INFERENCE_OK:
                    successful_comparisons += 1

                    if max_score < score:
                        max_score = score
                        speaker_with_max_score = speach_id
                        max_score_status = status
                        max_score_status_msg = status_msg

                else:
                    failed_comparisons += 1

                    if successful_comparisons == 0 and failed_comparisons == 1:
                        max_score_status = status
                        max_score_status_msg = status_msg

                if target_speach_id.get() == speach_id:
                    target_speaker_score = score
                    target_speaker_status = status
                    target_speaker_status_msg = status_msg

        if max_score == BaseLineModel.NEG_INF_SCORE:
            max_score = BaseLineModel.ZERO_SCORE

        scores.append({
            "enroll": str(enroll),
            "target": str(target),
            "mixed": str(mixed),
            "orig_score": orig_score,
            "score": target_speaker_score,
            "speaker_with_max_score": speaker_with_max_score,
            "max_score": max_score,
            "successful_comparisons": successful_comparisons,
            "failed_comparisons": failed_comparisons,
            "diarization_log": path_to_diarization_log,
            "target_status": target_speaker_status,
            "target_status_msg": target_speaker_status_msg,
            "max_score_status": max_score_status,
            "max_score_speaker_status_msg": max_score_status_msg
        })

    df = pd.DataFrame(
        scores,
        columns=[
            "enroll",
            "target",
            "mixed",
            "orig_score",
            "score",
            "speaker_with_max_score",
            "max_score",
            "successful_comparisons",
            "failed_comparisons",
            "diarization_log",
            "target_status",
            "target_status_msg",
            "max_score_status",
            "max_score_speaker_status_msg"
        ]
    )

    return df

def main():
    source, target, data, n, gpu = arg_parse()

    veri_test2_mixed = audio_utilisator.read_mixed_csv(source)

    print("Start verification ...", end="\n\n")

    scores = veri_one_to_many(veri_test2_mixed, data, n, gpu)

    print("\nVerification was completed successfully", end="\n\n")

    target = target / Path("veri_one_to_many.csv")
    scores.to_csv(target)
    print(f"Output log: {str(target)}", end="\n\n")

if __name__ == "__main__":
    main()
