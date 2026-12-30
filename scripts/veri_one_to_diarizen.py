from pathlib import Path
from src.data import AudioSamples, audio_utilisator
from src.model import BaseLineModel, DiarizenModel

import argparse
import csv
import json
import pandas as pd


def arg_parse() -> tuple[
    Path, Path, Path, Path | None,
    int, int | None, str | None, int, bool
]:
    parser = argparse.ArgumentParser(
        description="File processing script"
    )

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
        "-s", "--start",
        type=int,
        default=0,
        help="Starting row position in the source DataFrame"
    )

    parser.add_argument(
        "-n", "--count",
        type=int,
        default=None,
        help="Number of rows to process"
    )

    parser.add_argument(
        "-g", "--gpu",
        type=str,
        default=None,
        help="PyTorch device, e.g. cuda:0"
    )

    parser.add_argument(
        "-b", "--batch",
        type=int,
        default=100,
        help="Number of results to write per batch"
    )

    parser.add_argument(
        "-a", "--append",
        action="store_true",
        help="Append results to the existing CSV file"
    )

    args = parser.parse_args()

    source = args.source
    target = args.target
    data = args.data
    log = args.log
    start = args.start
    n = args.count
    gpu = args.gpu
    batch_size = args.batch
    append = args.append

    if not source.is_file():
        parser.error(f"Source file does not exist: {source}")

    if not data.is_dir():
        parser.error(f"Dataset directory does not exist: {data}")

    if start < 0:
        parser.error("Start position must be non-negative")

    if n is not None and n < 0:
        parser.error("Number of rows must be non-negative")

    if batch_size <= 0:
        parser.error("Batch size must be positive")

    target.mkdir(parents=True, exist_ok=True)

    return source, target, data, log, start, n, gpu, batch_size, append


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


# TODO: orig indexes
def veri_one_to_custom_diarization(
    df_source: pd.DataFrame,
    path_to_data: Path,
    path_to_output: Path,
    path_to_diariz_logs: Path | str | None,
    start: int,
    n: int | None,
    gpu: str | None,
    batch_size: int = 100,
    append: bool = False
) -> None:

    if batch_size <= 0:
        raise ValueError("Batch size must be positive")

    if not 0 <= start <= len(df_source):
        raise ValueError(f"Invalid start position: {start}")

    if n is not None and n < 0:
        raise ValueError("Number of rows must be non-negative")

    end = len(df_source) if n is None else min(start + n, len(df_source))

    df_source = df_source.iloc[start:end]

    diarizen_model_device = gpu if gpu is not None else DiarizenModel.DEFAULT_MODEL_DEVICE

    veri_model_device = gpu if gpu is not None else BaseLineModel.DEFAULT_MODEL_DEVICE

    diarizen_model = DiarizenModel(model_device=diarizen_model_device)

    veri_model = BaseLineModel(model_device=veri_model_device)

    columns = [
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

    scores = []

    path_to_diariz_logs = Path(path_to_diariz_logs) if path_to_diariz_logs is not None else None

    if path_to_diariz_logs is not None:
        path_to_diariz_logs.mkdir(parents=True, exist_ok=True)

    max_id_iteration = len(df_source)

    file_mode = "a" if append else "w"

    write_header = not append or not path_to_output.exists() or path_to_output.stat().st_size == 0

    if append and not write_header:
        with path_to_output.open("r", encoding="utf-8", newline="") as file:
            existing_columns = next(csv.reader(file), None)

        if existing_columns != columns:
            raise ValueError("Existing CSV has incompatible columns")

    print(f"Source range: [{start}, {end})")
    print(f"Number of trials: {max_id_iteration}")

    with path_to_output.open(file_mode, encoding="utf-8", newline="") as file:

        writer = csv.DictWriter(file, fieldnames=columns)

        if write_header:
            writer.writeheader()
            file.flush()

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
                        path_to_diariz_log = path_to_diariz_logs / mixed.with_suffix(".json").name

                        with path_to_diariz_log.open("w", encoding="utf-8") as log_file:
                            json.dump(
                                diarization_log,
                                log_file,
                                indent=4,
                                ensure_ascii=False
                            )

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

            if len(scores) >= batch_size:
                writer.writerows(scores)
                file.flush()
                scores.clear()

        if scores:
            writer.writerows(scores)
            file.flush()
            scores.clear()


def main():
    source, target, data, log, start, n, gpu, batch_size, append = arg_parse()

    veri_test2_mixed = audio_utilisator.read_mixed_csv(source)

    path_to_output = target / "veri_one_to_diarizen.csv"

    print("Start verification ...", end="\n\n")

    veri_one_to_custom_diarization(
        df_source=veri_test2_mixed,
        path_to_data=data,
        path_to_output=path_to_output,
        path_to_diariz_logs=log,
        start=start,
        n=n,
        gpu=gpu,
        batch_size=batch_size,
        append=append
    )

    print("\nVerification was completed successfully", end="\n\n")

    print(f"Output log: {path_to_output}", end="\n\n")


if __name__ == "__main__":
    main()