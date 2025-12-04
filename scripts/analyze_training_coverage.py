#!/usr/bin/env python3
"""scripts/analyze_training_coverage.py

Compares training and test datasets used for HDNNP learning to identify
potential coverage gaps in compositions, bond distances, and bond angles.

The script loads structure files listed in ``splits.json`` and produces
summary reports as well as diagnostic plots that highlight regions where the
test distribution exceeds that of the training data.  These insights are
intended to guide the selection of additional training structures that can
improve energy prediction accuracy on the provided test set.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, MutableMapping, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Project configuration helpers
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from hdnnp import config as hdnnp_config  # noqa: E402  pylint: disable=wrong-import-position

# ---------------------------------------------------------------------------
# Logging utilities
# ---------------------------------------------------------------------------
RESET = "\033[0m"
BOLD = "\033[1m"
GREEN = "\033[32m"
CYAN = "\033[36m"
YELLOW = "\033[33m"
RED = "\033[31m"


def log(message: str, level: str = "INFO") -> None:
    colors = {"INFO": GREEN, "DEBUG": CYAN, "WARN": YELLOW, "ERROR": RED}
    print(f"{colors.get(level, RESET)}[{level}]{RESET} {message}")


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------
@dataclass
class DatasetStatistics:
    compositions: pd.DataFrame
    distances_by_pair: Mapping[str, List[float]]
    angles_by_triplet: Mapping[str, List[float]]
    missing_files: List[str]


# ---------------------------------------------------------------------------
# Core numerical helpers
# ---------------------------------------------------------------------------
def minimal_image_displacement(diff: np.ndarray, cell: np.ndarray) -> np.ndarray:
    """Apply the minimum image convention for periodic boundary conditions."""
    if cell.size == 0:
        return diff
    try:
        inv_cell = np.linalg.inv(cell)
    except np.linalg.LinAlgError:
        return diff
    wrapped = diff - cell @ np.round(inv_cell @ diff)
    return wrapped


def compute_pairwise_distances(R: np.ndarray, cell: np.ndarray) -> np.ndarray:
    """Return an upper-triangular matrix of pairwise distances."""
    n_atoms = R.shape[0]
    distances = np.zeros((n_atoms, n_atoms), dtype=float)
    for i in range(n_atoms):
        for j in range(i + 1, n_atoms):
            disp = minimal_image_displacement(R[j] - R[i], cell)
            distances[i, j] = np.linalg.norm(disp)
    return distances


def compute_all_angles(
    R: np.ndarray,
    Z: np.ndarray,
    cell: np.ndarray,
    r_cut: float,
    z2element: Mapping[int, str],
) -> Mapping[str, List[float]]:
    """
    Compute all bond angles for atoms whose neighbors lie within ``r_cut``.

    Returns a mapping from a triplet label ("A-B-(C)") to a list of angles in
    degrees.  The label encodes the neighbour species (sorted alphabetically)
    and the central species enclosed in parentheses.
    """
    n_atoms = R.shape[0]
    angle_map: MutableMapping[str, List[float]] = defaultdict(list)

    for center_idx in range(n_atoms):
        center_species = z2element.get(int(Z[center_idx]))
        if center_species is None:
            continue

        neighbor_vectors: Dict[int, np.ndarray] = {}
        for other_idx in range(n_atoms):
            if center_idx == other_idx:
                continue
            disp = minimal_image_displacement(R[other_idx] - R[center_idx], cell)
            dist = np.linalg.norm(disp)
            if dist < r_cut and dist > 1e-8:
                neighbor_vectors[other_idx] = disp

        if len(neighbor_vectors) < 2:
            continue

        neighbor_indices = list(neighbor_vectors.keys())
        for idx_a in range(len(neighbor_indices)):
            for idx_b in range(idx_a + 1, len(neighbor_indices)):
                j = neighbor_indices[idx_a]
                k = neighbor_indices[idx_b]
                vec_j = neighbor_vectors[j]
                vec_k = neighbor_vectors[k]

                denom = np.linalg.norm(vec_j) * np.linalg.norm(vec_k)
                if denom < 1e-8:
                    continue
                cos_angle = np.dot(vec_j, vec_k) / denom
                cos_angle = np.clip(cos_angle, -1.0, 1.0)
                angle = np.degrees(np.arccos(cos_angle))

                neighbor_species = [
                    z2element.get(int(Z[j])),
                    z2element.get(int(Z[k])),
                ]
                if None in neighbor_species:
                    continue
                triplet_label = f"{'-'.join(sorted(neighbor_species))}-({center_species})"
                angle_map[triplet_label].append(angle)

    return angle_map


# ---------------------------------------------------------------------------
# Dataset parsing
# ---------------------------------------------------------------------------
def gather_dataset_statistics(
    file_stems: Iterable[str],
    processed_dir: Path,
    r_cut: float,
    species: Sequence[str],
    z2element: Mapping[int, str],
) -> DatasetStatistics:
    """Collect composition, distance, and angle statistics for the dataset."""
    composition_records: List[Dict[str, float]] = []
    distance_map: MutableMapping[str, List[float]] = defaultdict(list)
    angle_map: MutableMapping[str, List[float]] = defaultdict(list)
    missing_files: List[str] = []

    species = tuple(species)
    for file_stem in tqdm(file_stems, desc="Processing structures"):
        npz_path = processed_dir / f"{file_stem}.npz"
        if not npz_path.exists():
            missing_files.append(file_stem)
            log(f"File not found: {npz_path}", level="WARN")
            continue

        with np.load(npz_path) as data:
            R = data["R"]
            Z = data["Z"]
            cell = data["cell"] if "cell" in data else np.zeros((0, 0))

        n_atoms = int(len(Z))
        if n_atoms == 0:
            continue

        counter = Counter(int(z) for z in Z)
        comp_counts = {z2element.get(z, str(z)): count for z, count in counter.items()}
        record = {
            "structure": file_stem,
            "n_atoms": n_atoms,
        }
        for sp in species:
            count = int(comp_counts.get(sp, 0))
            record[f"{sp}_count"] = count
            record[f"{sp}_fraction"] = count / n_atoms
        composition_records.append(record)

        dist_matrix = compute_pairwise_distances(R, cell)
        for i in range(n_atoms):
            for j in range(i + 1, n_atoms):
                species_i = z2element.get(int(Z[i]))
                species_j = z2element.get(int(Z[j]))
                if species_i is None or species_j is None:
                    continue
                pair_label = "-".join(sorted((species_i, species_j)))
                distance_map[pair_label].append(dist_matrix[i, j])

        angle_data = compute_all_angles(R, Z, cell, r_cut, z2element)
        for triplet_label, angle_values in angle_data.items():
            angle_map[triplet_label].extend(angle_values)

    composition_df = pd.DataFrame.from_records(composition_records)
    if composition_df.empty:
        composition_df = pd.DataFrame(columns=["structure", "n_atoms"] + [f"{sp}_{field}" for sp in species for field in ("count", "fraction")])

    return DatasetStatistics(
        compositions=composition_df,
        distances_by_pair=distance_map,
        angles_by_triplet=angle_map,
        missing_files=missing_files,
    )


# ---------------------------------------------------------------------------
# Analytical helpers
# ---------------------------------------------------------------------------
def compute_histogram_difference(
    train_values: Sequence[float],
    test_values: Sequence[float],
    n_bins: int,
    value_range: Tuple[float, float],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    train_hist, bin_edges = np.histogram(train_values, bins=n_bins, range=value_range, density=True)
    test_hist, _ = np.histogram(test_values, bins=n_bins, range=value_range, density=True)
    diff = test_hist - train_hist
    return bin_edges, train_hist, test_hist, diff


def summarize_distribution_gaps(
    bin_edges: np.ndarray,
    diff: np.ndarray,
    threshold: float,
    top_k: int = 5,
) -> List[Dict[str, float]]:
    candidate_idx = np.where(diff > threshold)[0]
    if candidate_idx.size == 0:
        return []
    sorted_idx = candidate_idx[np.argsort(diff[candidate_idx])[::-1]]
    results: List[Dict[str, float]] = []
    for idx in sorted_idx[:top_k]:
        results.append(
            {
                "range_min": float(bin_edges[idx]),
                "range_max": float(bin_edges[idx + 1]),
                "excess_density": float(diff[idx]),
            }
        )
    return results


def identify_stoichiometry_gaps(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    species: Sequence[str],
) -> Dict[str, List[Dict[str, object]]]:
    """Return stoichiometries and fractions that appear in test but not in train."""
    train_stoichiometries = {
        tuple(int(row[f"{sp}_count"]) for sp in species)
        for _, row in train_df.iterrows()
    }
    test_only_structures: List[Dict[str, object]] = []
    for _, row in test_df.iterrows():
        stoich = tuple(int(row[f"{sp}_count"]) for sp in species)
        if stoich not in train_stoichiometries:
            test_only_structures.append(
                {
                    "structure": row["structure"],
                    "stoichiometry": {
                        sp: int(row[f"{sp}_count"]) for sp in species
                    },
                }
            )

    fraction_range = {
        sp: (
            float(train_df[f"{sp}_fraction"].min()) if not train_df.empty else float("nan"),
            float(train_df[f"{sp}_fraction"].max()) if not train_df.empty else float("nan"),
        )
        for sp in species
    }

    fraction_outliers: List[Dict[str, object]] = []
    for _, row in test_df.iterrows():
        for sp in species:
            frac = float(row[f"{sp}_fraction"])
            frac_min, frac_max = fraction_range[sp]
            if np.isnan(frac_min) or np.isnan(frac_max):
                continue
            if frac < frac_min - 1e-6 or frac > frac_max + 1e-6:
                fraction_outliers.append(
                    {
                        "structure": row["structure"],
                        "species": sp,
                        "fraction": frac,
                        "train_range": (frac_min, frac_max),
                    }
                )
    return {
        "missing_stoichiometries": test_only_structures,
        "fraction_outliers": fraction_outliers,
        "train_fraction_range": fraction_range,
    }


# ---------------------------------------------------------------------------
# Plotting helpers
# ---------------------------------------------------------------------------
def plot_composition_histograms(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    species: Sequence[str],
    output_path: Path,
) -> None:
    bins = np.linspace(0, 1, 21)
    fig, axes = plt.subplots(len(species), 1, figsize=(8, 3 * len(species)), sharex=True)
    if len(species) == 1:
        axes = [axes]
    for ax, sp in zip(axes, species):
        if not train_df.empty:
            ax.hist(train_df[f"{sp}_fraction"], bins=bins, alpha=0.6, label="Train", color="#1f77b4")
        if not test_df.empty:
            ax.hist(test_df[f"{sp}_fraction"], bins=bins, alpha=0.6, label="Test", color="#d62728")
        ax.set_ylabel(f"Count ({sp} fraction)")
        ax.legend()
        ax.grid(True, linestyle="--", alpha=0.4)
    axes[-1].set_xlabel("Atomic fraction")
    fig.suptitle("Per-structure composition fractions", fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(output_path, dpi=hdnnp_config.PLOT_DPI)
    plt.close(fig)


def plot_stoichiometry_scatter(
    dataset_df: pd.DataFrame,
    species: Sequence[str],
    output_path: Path,
    title_prefix: str,
) -> None:
    if len(species) < 3 or dataset_df.empty:
        return
    fig, ax = plt.subplots(figsize=(7, 6))
    scatter = ax.scatter(
        dataset_df[f"{species[0]}_count"],
        dataset_df[f"{species[1]}_count"],
        c=dataset_df[f"{species[2]}_fraction"],
        cmap="viridis",
        s=80,
        edgecolor="k",
        alpha=0.8,
    )
    ax.set_xlabel(f"{species[0]} count")
    ax.set_ylabel(f"{species[1]} count")
    ax.set_title(f"{title_prefix} stoichiometry (color = {species[2]} fraction)")
    cbar = fig.colorbar(scatter, ax=ax)
    cbar.set_label(f"{species[2]} fraction")
    ax.grid(True, linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(output_path, dpi=hdnnp_config.PLOT_DPI)
    plt.close(fig)


def plot_distribution_differences(
    bin_edges: np.ndarray,
    train_hist: np.ndarray,
    test_hist: np.ndarray,
    diff: np.ndarray,
    xlabel: str,
    title: str,
    output_path: Path,
) -> None:
    centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    width = bin_edges[1] - bin_edges[0] if len(bin_edges) > 1 else 1.0

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    axes[0].plot(centers, train_hist, label="Train", color="#1f77b4")
    axes[0].plot(centers, test_hist, label="Test", color="#d62728", linestyle="--")
    axes[0].set_ylabel("Density")
    axes[0].legend()

    axes[1].bar(centers, diff, width=width, color="#2ca02c", alpha=0.7)
    axes[1].axhline(0, color="grey", linestyle="--", linewidth=1)
    axes[1].set_xlabel(xlabel)
    axes[1].set_ylabel("Test - Train")

    fig.suptitle(title, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(output_path, dpi=hdnnp_config.PLOT_DPI)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Reporting helpers
# ---------------------------------------------------------------------------
def write_text_report(
    output_path: Path,
    composition_summary: Mapping[str, object],
    distance_summary: Mapping[str, List[Dict[str, float]]],
    angle_summary: Mapping[str, List[Dict[str, float]]],
    missing_train: Sequence[str],
    missing_test: Sequence[str],
) -> None:
    with output_path.open("w", encoding="utf-8") as fh:
        fh.write("Coverage analysis summary\n")
        fh.write("=" * 80 + "\n\n")

        if missing_train:
            fh.write("Missing training files\n----------------------\n")
            for item in missing_train:
                fh.write(f"- {item}\n")
            fh.write("\n")
        if missing_test:
            fh.write("Missing test files\n-------------------\n")
            for item in missing_test:
                fh.write(f"- {item}\n")
            fh.write("\n")

        fh.write("Composition coverage\n---------------------\n")
        missing_stoich = composition_summary.get("missing_stoichiometries", [])
        if missing_stoich:
            fh.write("Structures with stoichiometries absent from training data:\n")
            for item in missing_stoich:
                stoich_str = ", ".join(f"{sp}:{count}" for sp, count in item["stoichiometry"].items())
                fh.write(f"  - {item['structure']} ({stoich_str})\n")
        else:
            fh.write("No unseen stoichiometries detected in the test set.\n")
        fh.write("\n")

        fraction_outliers = composition_summary.get("fraction_outliers", [])
        if fraction_outliers:
            fh.write("Test structures with element fractions outside the training range:\n")
            for item in fraction_outliers:
                rng = item["train_range"]
                fh.write(
                    f"  - {item['structure']}: {item['species']} fraction {item['fraction']:.3f} "
                    f"(train range {rng[0]:.3f}-{rng[1]:.3f})\n"
                )
        else:
            fh.write("All test fractions lie within the training range.\n")
        fh.write("\n")

        fh.write("Distance gaps\n-------------\n")
        if distance_summary:
            for pair, gaps in distance_summary.items():
                if not gaps:
                    continue
                fh.write(f"Pair {pair}:\n")
                for gap in gaps:
                    fh.write(
                        f"  - {gap['range_min']:.2f}-{gap['range_max']:.2f} Å : "
                        f"test density exceeds train by {gap['excess_density']:.4f}\n"
                    )
        else:
            fh.write("No distance gaps detected above the threshold.\n")
        fh.write("\n")

        fh.write("Angle gaps\n----------\n")
        if angle_summary:
            for triplet, gaps in angle_summary.items():
                if not gaps:
                    continue
                fh.write(f"Triplet {triplet}:\n")
                for gap in gaps:
                    fh.write(
                        f"  - {gap['range_min']:.1f}-{gap['range_max']:.1f}° : "
                        f"test density exceeds train by {gap['excess_density']:.4f}\n"
                    )
        else:
            fh.write("No angle gaps detected above the threshold.\n")


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze training coverage gaps.")
    parser.add_argument(
        "--checkpoint-dir",
        "-c",
        type=Path,
        help="Checkpoint directory containing config_used.json and analysis outputs.",
    )
    parser.add_argument(
        "--processed-dir",
        type=Path,
        help="Directory with processed .npz files (overrides checkpoint config).",
    )
    parser.add_argument(
        "--splits-path",
        type=Path,
        help="Path to splits.json (overrides checkpoint config).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Directory to write analysis results (defaults to checkpoint_dir/coverage_analysis).",
    )
    parser.add_argument(
        "--r-cut",
        type=float,
        default=None,
        help="Cutoff radius for angle calculations (defaults to config R_CUT).",
    )
    parser.add_argument(
        "--distance-max",
        type=float,
        default=8.0,
        help="Maximum distance for histogram calculations.",
    )
    parser.add_argument(
        "--distance-bins",
        type=int,
        default=200,
        help="Number of bins for distance histograms.",
    )
    parser.add_argument(
        "--angle-bins",
        type=int,
        default=90,
        help="Number of bins for angle histograms (0-180°).",
    )
    parser.add_argument(
        "--diff-threshold",
        type=float,
        default=0.01,
        help="Minimum density difference (test - train) to report as a gap.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Maximum number of gaps per pair/triplet to list in the summary.",
    )
    return parser.parse_args()


def load_configuration(args: argparse.Namespace) -> Tuple[Path, Path, float, Sequence[str], Dict[int, str]]:
    processed_dir = args.processed_dir
    splits_path = args.splits_path
    r_cut = args.r_cut
    species = hdnnp_config.SPECIES
    z2element = {int(k): v for k, v in hdnnp_config.Z2ELEMENT.items()}

    if args.checkpoint_dir is not None:
        config_path = args.checkpoint_dir / "config_used.json"
        if not config_path.exists():
            log(f"config_used.json not found at {config_path}", level="ERROR")
            sys.exit(1)
        with config_path.open("r", encoding="utf-8") as fh:
            config_data = json.load(fh)
        processed_dir = Path(
            config_data.get("PROCESSED_DATA_DIR", processed_dir or hdnnp_config.PROCESSED_DATA_DIR)
        )
        r_cut = float(config_data.get("R_CUT", r_cut or hdnnp_config.R_CUT))
        species = tuple(config_data.get("SPECIES", species))
        config_z2element = config_data.get("Z2ELEMENT")
        if config_z2element:
            z2element = {int(k): v for k, v in config_z2element.items()}
        if splits_path is None:
            splits_path = processed_dir / config_data.get("SPLITS_FILENAME", hdnnp_config.SPLITS_FILENAME)

    processed_dir = processed_dir or hdnnp_config.PROCESSED_DATA_DIR
    splits_path = splits_path or processed_dir / hdnnp_config.SPLITS_FILENAME
    r_cut = r_cut or hdnnp_config.R_CUT

    return Path(processed_dir), Path(splits_path), float(r_cut), tuple(species), z2element


def main() -> None:
    args = parse_args()
    if args.checkpoint_dir is None and args.output_dir is None:
        log("--output-dir must be provided when --checkpoint-dir is omitted.", level="ERROR")
        sys.exit(1)

    processed_dir, splits_path, r_cut, species, z2element = load_configuration(args)

    if not splits_path.exists():
        log(f"splits.json not found at {splits_path}", level="ERROR")
        sys.exit(1)

    with splits_path.open("r", encoding="utf-8") as fh:
        splits = json.load(fh)
    train_files = splits.get("train", [])
    test_files = splits.get("test", [])

    output_dir = args.output_dir
    if output_dir is None:
        if args.checkpoint_dir is None:
            output_dir = Path("coverage_analysis")
        else:
            output_dir = args.checkpoint_dir / "coverage_analysis"
    output_dir.mkdir(parents=True, exist_ok=True)

    log("Collecting statistics for the training set...")
    train_stats = gather_dataset_statistics(train_files, processed_dir, r_cut, species, z2element)

    log("Collecting statistics for the test set...")
    test_stats = gather_dataset_statistics(test_files, processed_dir, r_cut, species, z2element)

    # Composition summaries
    composition_summary = identify_stoichiometry_gaps(train_stats.compositions, test_stats.compositions, species)

    # Distance summaries and plots
    distance_summary: Dict[str, List[Dict[str, float]]] = {}
    for pair in sorted(set(train_stats.distances_by_pair.keys()) | set(test_stats.distances_by_pair.keys())):
        train_values = train_stats.distances_by_pair.get(pair, [])
        test_values = test_stats.distances_by_pair.get(pair, [])
        if not train_values and not test_values:
            continue
        bin_edges, train_hist, test_hist, diff = compute_histogram_difference(
            train_values,
            test_values,
            n_bins=args.distance_bins,
            value_range=(0.0, args.distance_max),
        )
        gaps = summarize_distribution_gaps(bin_edges, diff, threshold=args.diff_threshold, top_k=args.top_k)
        distance_summary[pair] = gaps
        plot_path = output_dir / f"distance_{pair.replace('-', '_')}.png"
        plot_distribution_differences(
            bin_edges,
            train_hist,
            test_hist,
            diff,
            xlabel="Distance (Å)",
            title=f"Pair distance distributions: {pair}",
            output_path=plot_path,
        )

    # Angle summaries and plots
    angle_summary: Dict[str, List[Dict[str, float]]] = {}
    for triplet in sorted(set(train_stats.angles_by_triplet.keys()) | set(test_stats.angles_by_triplet.keys())):
        train_values = train_stats.angles_by_triplet.get(triplet, [])
        test_values = test_stats.angles_by_triplet.get(triplet, [])
        if not train_values and not test_values:
            continue
        bin_edges, train_hist, test_hist, diff = compute_histogram_difference(
            train_values,
            test_values,
            n_bins=args.angle_bins,
            value_range=(0.0, 180.0),
        )
        gaps = summarize_distribution_gaps(bin_edges, diff, threshold=args.diff_threshold, top_k=args.top_k)
        angle_summary[triplet] = gaps
        plot_path = output_dir / f"angle_{triplet.replace('(', '').replace(')', '').replace('-', '_')}.png"
        plot_distribution_differences(
            bin_edges,
            train_hist,
            test_hist,
            diff,
            xlabel="Angle (degrees)",
            title=f"Angle distributions: {triplet}",
            output_path=plot_path,
        )

    # Composition plots
    if not train_stats.compositions.empty or not test_stats.compositions.empty:
        plot_composition_histograms(
            train_stats.compositions,
            test_stats.compositions,
            species,
            output_dir / "composition_fraction_hist.png",
        )
        plot_stoichiometry_scatter(
            train_stats.compositions,
            species,
            output_path=output_dir / "train_stoichiometry_scatter.png",
            title_prefix="Train",
        )
        plot_stoichiometry_scatter(
            test_stats.compositions,
            species,
            output_path=output_dir / "test_stoichiometry_scatter.png",
            title_prefix="Test",
        )

    summary_json = {
        "composition": composition_summary,
        "distances": distance_summary,
        "angles": angle_summary,
        "missing_files": {
            "train": train_stats.missing_files,
            "test": test_stats.missing_files,
        },
        "parameters": {
            "processed_dir": str(processed_dir),
            "splits_path": str(splits_path),
            "r_cut": r_cut,
            "distance_max": args.distance_max,
            "distance_bins": args.distance_bins,
            "angle_bins": args.angle_bins,
            "diff_threshold": args.diff_threshold,
            "top_k": args.top_k,
        },
    }
    with (output_dir / "coverage_summary.json").open("w", encoding="utf-8") as fh:
        json.dump(summary_json, fh, indent=2, ensure_ascii=False)

    write_text_report(
        output_dir / "coverage_summary.txt",
        composition_summary,
        distance_summary,
        angle_summary,
        train_stats.missing_files,
        test_stats.missing_files,
    )

    log(f"Analysis complete. Results saved to {output_dir}", level="INFO")


if __name__ == "__main__":
    main()
