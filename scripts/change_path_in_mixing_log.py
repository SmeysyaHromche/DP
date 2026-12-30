from pathlib import Path
import argparse
import pandas as pd
import yaml


def repath(config_path: str | Path) -> None:

    config_path = Path(config_path)

    with config_path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    path_to_csv = Path(config["file"])

    if not path_to_csv.is_file():
        raise FileNotFoundError(f"Expected CSV file, got {path_to_csv}")

    df = pd.read_csv(path_to_csv)

    for col, replace_metadata in config["cols"].items():

        if col not in df.columns:
            raise ValueError(f"Column '{col}' not found in CSV")

        old_subpath = replace_metadata["old_subpath"]
        new_subpath = replace_metadata["new_subpath"]

        df[col] = df[col].astype("string").str.replace(
            old_subpath,
            new_subpath,
            regex=False
        )

    df.to_csv(path_to_csv, index=False)

    print(f"CSV successfully updated: {path_to_csv}")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "config",
        type=Path,
        help="Path to YAML configuration"
    )

    args = parser.parse_args()

    repath(args.config)