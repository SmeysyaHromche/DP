from pathlib import Path
from sklearn.metrics import det_curve, DetCurveDisplay
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

def compute_det_eer(
    labels: np.ndarray,
    scores: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, float]:

    assert labels.shape == scores.shape

    far, frr, thresholds = det_curve(labels, scores)

    idx = int(np.argmin(np.abs(far - frr)))
    eer = float((far[idx] + frr[idx]) / 2)

    return far, frr, thresholds, idx, eer


def plot_det_curves(
    results: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, int, float]],
    save_path: str | Path,
    print_results: bool = True,
    dpi: int = 300,
) -> None:

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 8))

    for name, (far, frr, thresholds, idx, eer) in results.items():

        DetCurveDisplay(fpr=far,fnr=frr).plot(ax=ax, name=f"{name} (EER: {eer:.2%})")

        if print_results:
            print(f"{name}: EER = {eer:.2%}, Threshold = {thresholds[idx]:.6f}")

    ax.set_title("DET Curve Comparison")
    ax.set_xlabel("False Acceptance Rate (%)")
    ax.set_ylabel("False Rejection Rate (%)")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="upper right")

    fig.tight_layout()
    fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)

def plot_individual_det_curves(
    results: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, int, float]],
    save_dir: str | Path,
    print_results: bool = True,
    dpi: int = 300,
) -> None:

    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    for name, (far, frr, thresholds, idx, eer) in results.items():

        fig, ax = plt.subplots(figsize=(8, 8))

        DetCurveDisplay(fpr=far, fnr=frr).plot(ax=ax, name=f"{name} (EER: {eer:.2%})")

        ax.set_title(f"DET Curve — {name}")
        ax.set_xlabel("False Acceptance Rate (%)")
        ax.set_ylabel("False Rejection Rate (%)")
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(loc="upper right")

        fig.tight_layout()

        fig.savefig(save_dir / f"{name}_det.png", dpi=dpi, bbox_inches="tight")

        plt.close(fig)

        if print_results:
            print(f"{name}: EER = {eer:.2%}, Threshold = {thresholds[idx]:.6f}")

def plot_score_histogram(
    labels: np.ndarray,
    scores: np.ndarray,
    save_path: str | Path,
    threshold: float | None = None,
    title: str = "Score Distribution",
    bins: int = 50,
    density: bool = True,
    dpi: int = 300,
) -> None:

    assert labels.shape == scores.shape

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    target_scores = scores[labels == 1]
    non_target_scores = scores[labels == 0]

    bin_edges = np.histogram_bin_edges(scores, bins=bins)

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.hist(
        target_scores,
        bins=bin_edges,
        alpha=0.5,
        density=density,
        color="royalblue",
        label="Target",
    )

    ax.hist(
        non_target_scores,
        bins=bin_edges,
        alpha=0.5,
        density=density,
        color="tomato",
        label="Non-target",
    )

    if threshold is not None:
        ax.axvline(
            threshold,
            color="black",
            linestyle="--",
            label=f"Threshold: {threshold:.4f}",
        )

    ax.set_title(title)
    ax.set_xlabel("Score")
    ax.set_ylabel("Density" if density else "Count")
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.3)

    fig.tight_layout()
    fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)

def load_scores(csv_path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    df = pd.read_csv(csv_path)

    if "orig_score" not in df.columns:
        raise ValueError(f"{csv_path}: missing column 'orig_score'")

    if "max_score" in df.columns:
        score_column = "max_score"
    elif "score" in df.columns:
        score_column = "score"
    else:
        raise ValueError(f"{csv_path}: missing 'max_score' or 'score'")

    labels = pd.to_numeric(df["orig_score"], errors="raise").to_numpy(dtype=float)
    scores = pd.to_numeric(df[score_column], errors="raise").to_numpy(dtype=float)

    if not np.isfinite(labels).all() or not np.isfinite(scores).all():
        raise ValueError(f"{csv_path}: labels and scores must be finite")

    if set(np.unique(labels)) != {0, 1}:
        raise ValueError(f"{csv_path}: orig_score must contain both 0 and 1")

    return labels.astype(int), scores