from pathlib import Path
from src.data import audio_utilisator, AudioSamples
from src.model import BaseLineModel

import argparse
import csv
import pandas as pd


def arg_parse() -> tuple[Path, Path, Path, int, int | None, str | None, int, bool]:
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

    return source, target, data, start, n, gpu, batch_size, append


# TODO: orig indexes
def veri_one_to_mixed(
    df_source: pd.DataFrame,
    path_to_data: Path,
    path_to_output: Path,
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

    device = gpu if gpu is not None else BaseLineModel.DEFAULT_MODEL_DEVICE

    model = BaseLineModel(model_device=device)

    columns = [
        "enroll",
        "target",
        "orig_score",
        "mixed",
        "score",
        "status",
        "status_msg"
    ]

    scores = []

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

        for actual_id_iteration, (_, row) in enumerate(
            df_source.iterrows(),
            start=1
        ):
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

            if len(scores) >= batch_size:
                writer.writerows(scores)
                file.flush()
                scores.clear()

        if scores:
            writer.writerows(scores)
            file.flush()
            scores.clear()


def main():
    source, target, data, start, n, gpu, batch_size, append = arg_parse()

    veri_test2_mixed = audio_utilisator.read_mixed_csv(source)

    path_to_output = target / "veri_one_to_mixed.csv"

    print("Start verification ...", end="\n\n")

    veri_one_to_mixed(
        df_source=veri_test2_mixed,
        path_to_data=data,
        path_to_output=path_to_output,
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