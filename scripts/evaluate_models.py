from pathlib import Path
from src.metrics import metrics

import argparse
import matplotlib
import numpy as np
import yaml

matplotlib.use("Agg")

def evaluate(config_path: str | Path) -> None:

    config_path = Path(config_path)

    with config_path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    models = config["models"]

    dpi = config.get("dpi", 300)
    print_results = config.get("print_results", True)

    combined = config.get("det_combined", {})
    individual = config.get("det_individual", {})
    histogram = config.get("score_histogram", {})

    results = {}
    predictions = {}

    for name, csv_path in models.items():

        labels, scores = metrics.load_scores(csv_path)

        results[name] = metrics.compute_det_eer(labels, scores)
        predictions[name] = (labels, scores)

        if print_results:

            _, _, thresholds, idx, eer = results[name]

            print(f"{name}: EER = {eer:.2%}, Threshold = {thresholds[idx]:.6f}")

    if combined.get("enabled", False):

        metrics.plot_det_curves(
            results=results,
            save_path=Path(combined["save_dir"]) / "det_comparison.png",
            print_results=False,
            dpi=dpi,
        )

    if individual.get("enabled", False):

        metrics.plot_individual_det_curves(
            results=results,
            save_dir=Path(individual["save_dir"]),
            print_results=False,
            dpi=dpi,
        )

    if histogram.get("enabled", False):

        save_dir = Path(histogram["save_dir"])

        for name, (labels, scores) in predictions.items():

            _, _, thresholds, idx, eer = results[name]
            threshold = float(thresholds[idx])

            metrics.plot_score_histogram(
                labels=labels,
                scores=scores,
                save_path=save_dir / f"{name}_histogram.png",
                threshold=threshold if np.isfinite(threshold) else None,
                title=f"{name} - EER: {eer:.2%}",
                bins=histogram.get("bins", 50),
                density=histogram.get("density", True),
                dpi=dpi
            )


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument("config",
        type=Path,
        help="Path to YAML configuration",
    )

    args = parser.parse_args()

    evaluate(args.config)