#!/usr/bin/env python3
"""Analyze differences in local environments between train/test splits.

This script loads structures specified in ``splits.json`` (see
``hdnnp.config`` for defaults) and computes several local environment
descriptors for each atom:

* Voronoi (atomic) volume using pymatgen/ASE if available.
* Local strain (Green--Lagrange / von Mises equivalent) with respect to a
  reference structure.
* Per-atom energy predicted by a trained HDNNP checkpoint (optional).
* Force magnitudes.

Distributions for train and test splits are compared numerically and via
plots saved to the output directory.

The implementation intentionally degrades gracefully when optional
dependencies (pymatgen, ASE, matplotlib, torch) are unavailable by skipping
the corresponding analyses while reporting the reason to stdout.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, MutableMapping, Optional, Set, Tuple


def _import_or_none(module_name: str):
    """Utility to import a module lazily."""

    try:  # pragma: no cover - runtime guard
        module = __import__(module_name, fromlist=["*"])
    except ImportError:
        return None
    return module


np = _import_or_none("numpy")  # type: ignore
plt = None  # Matplotlib pyplot handle (if available)

if np is None:  # pragma: no cover - runtime guard
    raise ImportError("numpy is required to run this script.")

_matplotlib = _import_or_none("matplotlib")
if _matplotlib is not None:  # pragma: no cover - optional dependency
    from matplotlib import pyplot as plt  # type: ignore

torch = _import_or_none("torch")  # pragma: no cover - optional dependency

# Optional Voronoi backends -------------------------------------------------
_pymatgen_core = _import_or_none("pymatgen.core")  # type: ignore
_pymatgen_local_env = _import_or_none("pymatgen.analysis.local_env")  # type: ignore
_ase_atoms = _import_or_none("ase.atoms")  # type: ignore
_ase_analysis = _import_or_none("ase.geometry.analysis")  # type: ignore


# ---------------------------------------------------------------------------
# Project configuration
# ---------------------------------------------------------------------------
project_root = Path(__file__).resolve().parents[1]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from hdnnp import config as hdnnp_config


# ---------------------------------------------------------------------------
# Helper dataclasses
# ---------------------------------------------------------------------------
@dataclass
class MetricAccumulator:
    """Container to accumulate metric arrays per split and element."""

    per_split: MutableMapping[str, Dict[str, List[float]]] = field(
        default_factory=lambda: {
            "train": {"all": []},
            "test": {"all": []},
        }
    )

    def ensure_species(self, split: str, species: str) -> None:
        if species not in self.per_split.setdefault(split, {"all": []}):
            self.per_split[split][species] = []

    def add(self, split: str, species: Optional[str], value: float) -> None:
        if math.isnan(value) or math.isinf(value):
            return
        self.per_split.setdefault(split, {"all": []})
        self.per_split[split]["all"].append(value)
        if species:
            self.ensure_species(split, species)
            self.per_split[split][species].append(value)


# ---------------------------------------------------------------------------
# Numerical helpers
# ---------------------------------------------------------------------------
def load_npz_structure(npz_path: Path) -> Dict[str, np.ndarray]:
    """Load a structure saved by ``run_extract.py``."""

    if not npz_path.exists():
        raise FileNotFoundError(f"Structure file not found: {npz_path}")
    data = np.load(npz_path)
    required_keys = {"R", "Z", "cell", "F"}
    missing = required_keys - set(data.files)
    if missing:
        raise KeyError(f"Missing keys {missing} in {npz_path}")
    return {key: data[key] for key in data.files}


def extract_atomic_energies(structure: Mapping[str, np.ndarray]) -> Tuple[Optional[np.ndarray], Optional[str]]:
    """Extract per-atom energies from a loaded structure if present."""

    # Direct per-atom energy fields -------------------------------------------------
    for key in ("E_atom", "atomic_energies", "atom_energies"):
        if key in structure:
            values = np.asarray(structure[key], dtype=float).reshape(-1)
            return values, key

    # Uniform share of total energy -------------------------------------------------
    if "E" in structure and "R" in structure:
        total = float(np.asarray(structure["E"], dtype=float).reshape(-1)[0])
        num_atoms = int(np.asarray(structure["R"]).shape[0])
        if num_atoms > 0:
            per_atom = np.full(num_atoms, total / num_atoms, dtype=float)
            return per_atom, "E"

    return None, None


def map_species(Z: np.ndarray, z2element: Mapping[int, str]) -> List[str]:
    """Map atomic numbers to element symbols."""

    return [z2element.get(int(z), f"Z{int(z)}") for z in Z]


def compute_neighbor_vectors(
    positions: np.ndarray,
    cell: np.ndarray,
    cutoff: float,
    index: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute neighbor vectors within ``cutoff`` using MIC."""

    inv_cell = np.linalg.inv(cell)
    frac = positions @ inv_cell
    target_frac = frac[index]
    diff_frac = frac - target_frac
    diff_frac -= np.round(diff_frac)
    diff_cart = diff_frac @ cell
    distances = np.linalg.norm(diff_cart, axis=1)
    mask = (distances > 1e-8) & (distances < cutoff)
    neighbor_vectors = diff_cart[mask]
    neighbor_indices = np.nonzero(mask)[0]
    neighbor_distances = distances[mask]
    order = np.argsort(neighbor_distances)
    return neighbor_vectors[order], neighbor_indices[order], neighbor_distances[order]


def compute_deformation_strain(
    current_vectors: np.ndarray,
    reference_vectors: np.ndarray,
    max_neighbors: int = 12,
) -> float:
    """Compute von Mises equivalent strain comparing local neighbor vectors."""

    if current_vectors.shape[0] < 3 or reference_vectors.shape[0] < 3:
        return float("nan")
    k = min(current_vectors.shape[0], reference_vectors.shape[0], max_neighbors)
    cur = current_vectors[:k]
    ref = reference_vectors[:k]
    try:
        # Solve ref @ F^T ≈ cur  (least squares)
        f_t, *_ = np.linalg.lstsq(ref, cur, rcond=None)
    except np.linalg.LinAlgError:
        return float("nan")
    F = f_t.T
    C = F.T @ F
    strain_tensor = 0.5 * (C - np.identity(3))
    mean_strain = np.trace(strain_tensor) / 3.0
    deviator = strain_tensor - np.identity(3) * mean_strain
    von_mises = math.sqrt(1.5 * np.sum(deviator**2))
    return float(von_mises)


# ---------------------------------------------------------------------------
# Optional calculators
# ---------------------------------------------------------------------------
class VoronoiVolumeCalculator:
    """Compute atomic Voronoi volumes using pymatgen or ASE if available."""

    def __init__(self, z2element: Mapping[int, str]) -> None:
        self.z2element = {int(k): v for k, v in z2element.items()}
        self._backend = None
        self._unavailable_reason: Optional[str] = None

        if _pymatgen_core and _pymatgen_local_env:  # pragma: no cover
            Lattice = getattr(_pymatgen_core, "Lattice", None)
            Structure = getattr(_pymatgen_core, "Structure", None)
            VoronoiAnalyzer = getattr(_pymatgen_local_env, "VoronoiAnalyzer", None)
            VoronoiNN = getattr(_pymatgen_local_env, "VoronoiNN", None)
            if Lattice and Structure:
                if VoronoiAnalyzer:
                    self._backend = ("pymatgen_analyzer", Lattice, Structure, VoronoiAnalyzer)
                elif VoronoiNN:
                    self._backend = ("pymatgen_nn", Lattice, Structure, VoronoiNN)

        if self._backend is None and _ase_atoms and _ase_analysis:  # pragma: no cover
            Atoms = getattr(_ase_atoms, "Atoms", None)
            Analysis = getattr(_ase_analysis, "Analysis", None)
            if Atoms and Analysis:
                if hasattr(Analysis, "get_voronoi_volumes"):
                    self._backend = ("ase", Atoms, Analysis)
                else:
                    self._unavailable_reason = (
                        "ASE available but Analysis.get_voronoi_volumes() is missing. "
                        "Upgrade ASE or install pymatgen for Voronoi analysis."
                    )

        if self._backend is None and self._unavailable_reason is None:
            self._unavailable_reason = "No supported Voronoi backend (pymatgen/ASE) is available."

    @property
    def available(self) -> bool:
        return self._backend is not None

    @property
    def unavailable_reason(self) -> Optional[str]:
        return self._unavailable_reason

    def compute(self, cell: np.ndarray, positions: np.ndarray, Z: np.ndarray) -> np.ndarray:
        if not self.available:
            raise RuntimeError("No Voronoi backend available.")
        backend = self._backend
        if backend[0] == "pymatgen_analyzer":  # pragma: no cover - requires pymatgen
            _, Lattice, Structure, VoronoiAnalyzer = backend
            species = [self.z2element[int(z)] for z in Z]
            lattice = Lattice(cell)
            structure = Structure(lattice, species, positions, coords_are_cartesian=True)
            analyzer = VoronoiAnalyzer(allow_pathological=True)
            analyzer.analyze_structure(structure, n=list(range(len(structure))))
            if hasattr(analyzer, "volumes"):
                volumes = analyzer.volumes
            else:
                volumes = []
                polyhedra = getattr(analyzer, "voronoi_polyhedra", {})
                for idx in range(len(structure)):
                    info = polyhedra.get(idx, {})
                    volumes.append(info.get("volume", float("nan")))
            return np.array(volumes, dtype=float)
        if backend[0] == "pymatgen_nn":  # pragma: no cover - requires pymatgen
            _, Lattice, Structure, VoronoiNN = backend
            species = [self.z2element[int(z)] for z in Z]
            lattice = Lattice(cell)
            structure = Structure(lattice, species, positions, coords_are_cartesian=True)
            nn = VoronoiNN(allow_pathological=True)
            volumes: List[float] = []
            for idx in range(len(structure)):
                poly_result = nn.get_voronoi_polyhedra(structure, idx)
                if isinstance(poly_result, tuple):
                    poly_info = poly_result[0]
                else:
                    poly_info = poly_result
                if isinstance(poly_info, Mapping):
                    iterable = poly_info.values()
                else:
                    iterable = poly_info  # type: ignore[assignment]
                total_volume = 0.0
                for facet in iterable:
                    if hasattr(facet, "get"):
                        total_volume += float(facet.get("volume", 0.0))
                    elif hasattr(facet, "volume"):
                        total_volume += float(getattr(facet, "volume", 0.0))
                volumes.append(total_volume)
            return np.array(volumes, dtype=float)
        # ASE backend ------------------------------------------------------
        _, Atoms, Analysis = backend
        species = [self.z2element.get(int(z), "X") for z in Z]
        atoms = Atoms(symbols=species, cell=cell, positions=positions, pbc=True)
        analysis = Analysis(atoms)
        if not hasattr(analysis, "get_voronoi_volumes"):
            raise AttributeError(
                "ASE Analysis instance lacks get_voronoi_volumes(). "
                "Upgrade ASE or install pymatgen to enable Voronoi analysis."
            )
        volumes = analysis.get_voronoi_volumes()
        return np.array(volumes, dtype=float)

    def disable(self, reason: str) -> None:
        """Disable the calculator after a runtime failure."""

        self._backend = None
        self._unavailable_reason = reason


class AtomicEnergyPredictor:
    """Predict per-atom energies using a trained HDNNP checkpoint."""

    def __init__(self, checkpoint_dir: Path) -> None:
        if torch is None:  # pragma: no cover - runtime guard
            raise ImportError("torch is required for atomic energy prediction.")
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.sym_calc = None
        self.model = None
        self._load_checkpoint(checkpoint_dir)

    def _load_checkpoint(self, checkpoint_dir: Path) -> None:
        from hdnnp.symmetry_calculator import SymmetryCalculator
        from hdnnp.model import HDNNPModel

        config_path = checkpoint_dir / "config_used.json"
        if config_path.exists():
            with open(config_path, "r", encoding="utf-8") as fh:
                saved = json.load(fh)
            for key, value in saved.items():
                if hasattr(hdnnp_config, key):
                    current = getattr(hdnnp_config, key)
                    if isinstance(current, Path):
                        setattr(hdnnp_config, key, Path(value))
                    else:
                        setattr(hdnnp_config, key, value)
        self.sym_calc = SymmetryCalculator()
        self.model = HDNNPModel(self.sym_calc.total_sf_dim).to(self.device)
        model_path = checkpoint_dir / hdnnp_config.TRAINED_MODEL_FILENAME
        if not model_path.exists():
            raise FileNotFoundError(f"Trained model not found at {model_path}")
        state = torch.load(model_path, map_location=self.device)
        self.model.load_state_dict(state)
        self.model.eval()

    def predict(self, R: np.ndarray, Z: np.ndarray, cell: np.ndarray) -> np.ndarray:
        if self.model is None or self.sym_calc is None:
            raise RuntimeError("Predictor not initialized.")
        with torch.no_grad():
            R_t = torch.tensor(R, dtype=torch.float32, device=self.device)
            Z_t = torch.tensor(Z, dtype=torch.long, device=self.device)
            cell_t = torch.tensor(cell, dtype=torch.float32, device=self.device)
            G = self.sym_calc.compute(R_t, Z_t, cell_t)
            energies = self.model(G, Z_t).detach().cpu().numpy()
        return energies


class LocalStrainCalculator:
    """Compute local strain relative to a reference structure."""

    def __init__(
        self,
        reference_positions: np.ndarray,
        reference_cell: np.ndarray,
        cutoff: float,
        max_neighbors: int = 12,
        name: Optional[str] = None,
    ) -> None:
        self.reference_positions = np.asarray(reference_positions, dtype=float)
        self.reference_cell = np.asarray(reference_cell, dtype=float)
        self.num_atoms = self.reference_positions.shape[0]
        self.cutoff = cutoff
        self.max_neighbors = max_neighbors
        self.reference_vectors = self._prepare_reference_vectors()
        self.reference_name = name or "unknown"

    @classmethod
    def from_path(
        cls, reference_path: Path, cutoff: float, max_neighbors: int = 12
    ) -> "LocalStrainCalculator":
        data = load_npz_structure(reference_path)
        return cls(
            data["R"].astype(float),
            data["cell"].astype(float),
            cutoff=cutoff,
            max_neighbors=max_neighbors,
            name=reference_path.stem,
        )

    def _prepare_reference_vectors(self) -> List[np.ndarray]:
        vectors: List[np.ndarray] = []
        for idx in range(self.reference_positions.shape[0]):
            neigh_vecs, _, _ = compute_neighbor_vectors(
                self.reference_positions, self.reference_cell, self.cutoff, idx
            )
            vectors.append(neigh_vecs)
        return vectors

    def compute(self, positions: np.ndarray, cell: np.ndarray) -> np.ndarray:
        if positions.shape[0] != len(self.reference_vectors):
            raise ValueError(
                "Reference structure and target structure must contain the same number of atoms"
            )
        strains = np.full(positions.shape[0], float("nan"), dtype=float)
        for idx in range(positions.shape[0]):
            current_vectors, _, _ = compute_neighbor_vectors(positions, cell, self.cutoff, idx)
            reference_vectors = self.reference_vectors[idx]
            strain = compute_deformation_strain(
                current_vectors, reference_vectors, max_neighbors=self.max_neighbors
            )
            strains[idx] = strain
        return strains


class LocalStrainLibrary:
    """Manage strain reference calculators keyed by atom count."""

    def __init__(self, cutoff: float, max_neighbors: int) -> None:
        self.cutoff = cutoff
        self.max_neighbors = max_neighbors
        self._calculators: Dict[int, LocalStrainCalculator] = {}
        self._reference_names: Dict[int, str] = {}
        self._warned_missing: Set[int] = set()

    @property
    def has_references(self) -> bool:
        return bool(self._calculators)

    def register_from_path(self, path: Path) -> Optional[int]:
        data = load_npz_structure(path)
        positions = data["R"]
        atom_count = int(positions.shape[0])
        if atom_count in self._calculators:
            return atom_count
        calculator = LocalStrainCalculator(
            positions,
            data["cell"],
            cutoff=self.cutoff,
            max_neighbors=self.max_neighbors,
            name=path.stem,
        )
        self._calculators[atom_count] = calculator
        self._reference_names[atom_count] = path.stem
        print(
            f"[INFO] Registered strain reference '{path.stem}' ({atom_count} atoms)."
        )
        return atom_count

    def get(self, atom_count: int) -> Optional[LocalStrainCalculator]:
        return self._calculators.get(int(atom_count))

    def warn_missing(self, atom_count: int, structure_name: str) -> None:
        atom_count = int(atom_count)
        if atom_count in self._warned_missing:
            return
        if self._reference_names:
            available = ", ".join(
                f"{name} ({count} atoms)"
                for count, name in sorted(self._reference_names.items())
            )
            detail = f"available references: {available}"
        else:
            detail = "no strain references registered"
        print(
            f"[WARN] Strain skipped for {structure_name}: no reference with {atom_count} atoms "
            f"({detail})."
        )
        self._warned_missing.add(atom_count)


# ---------------------------------------------------------------------------
# Plotting utilities
# ---------------------------------------------------------------------------
def _ensure_output_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def _clean_array(values: Iterable[float]) -> np.ndarray:
    arr = np.fromiter((v for v in values if not math.isnan(v) and not math.isinf(v)), dtype=float)
    return arr


def compute_summary(values: Iterable[float]) -> Dict[str, float]:
    arr = _clean_array(values)
    if arr.size == 0:
        return {"count": 0}
    percentiles = np.percentile(arr, [5, 25, 50, 75, 95])
    return {
        "count": int(arr.size),
        "mean": float(arr.mean()),
        "std": float(arr.std()),
        "min": float(arr.min()),
        "max": float(arr.max()),
        "p05": float(percentiles[0]),
        "p25": float(percentiles[1]),
        "median": float(percentiles[2]),
        "p75": float(percentiles[3]),
        "p95": float(percentiles[4]),
    }


def plot_histogram(
    train_values: Iterable[float],
    test_values: Iterable[float],
    title: str,
    xlabel: str,
    output_path: Path,
    bins: int = 60,
) -> None:
    if plt is None:  # pragma: no cover - optional plotting
        print(f"[WARN] matplotlib not available. Skipping plot: {output_path.name}")
        return
    train_arr = _clean_array(train_values)
    test_arr = _clean_array(test_values)
    if train_arr.size == 0 and test_arr.size == 0:
        print(f"[WARN] No data available for plot {title}. Skipping.")
        return
    combined = np.concatenate([train_arr, test_arr]) if test_arr.size else train_arr
    bin_edges = np.linspace(combined.min(), combined.max(), bins)
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=(8, 6))
    if train_arr.size:
        ax.hist(train_arr, bins=bin_edges, alpha=0.6, density=True, label="Train", color="tab:blue")
    if test_arr.size:
        ax.hist(test_arr, bins=bin_edges, alpha=0.6, density=True, label="Test", color="tab:orange")
    ax.set_title(title, fontweight="bold")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Density")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=hdnnp_config.PLOT_DPI)
    plt.close(fig)


def plot_cdf(
    train_values: Iterable[float],
    test_values: Iterable[float],
    title: str,
    xlabel: str,
    output_path: Path,
) -> None:
    if plt is None:  # pragma: no cover - optional plotting
        return
    train_arr = np.sort(_clean_array(train_values))
    test_arr = np.sort(_clean_array(test_values))
    if train_arr.size == 0 and test_arr.size == 0:
        return
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=(8, 6))
    if train_arr.size:
        y_train = np.linspace(0, 1, train_arr.size, endpoint=False)
        ax.step(train_arr, y_train, where="post", label="Train", color="tab:blue")
    if test_arr.size:
        y_test = np.linspace(0, 1, test_arr.size, endpoint=False)
        ax.step(test_arr, y_test, where="post", label="Test", color="tab:orange")
    ax.set_title(title, fontweight="bold")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Cumulative probability")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=hdnnp_config.PLOT_DPI)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main processing
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Quantitatively compare local environment metrics between train/test splits."
    )
    default_processed = hdnnp_config.PROCESSED_DATA_DIR
    default_splits = default_processed / hdnnp_config.SPLITS_FILENAME
    parser.add_argument(
        "--processed-dir",
        type=Path,
        default=default_processed,
        help="Directory containing processed .npz files.",
    )
    parser.add_argument(
        "--splits-json",
        type=Path,
        default=default_splits,
        help="Path to splits.json file describing train/test splits.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=default_processed / "analysis_local_env",
        help="Directory to store plots and summary files.",
    )
    parser.add_argument(
        "--reference-structure",
        type=str,
        default=None,
        help=(
            "Reference .npz filename (without extension) for strain calculations. "
            "If omitted, the first train structure is used."
        ),
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=None,
        help="Path to trained checkpoint directory for atomic energy prediction.",
    )
    parser.add_argument(
        "--max-structures",
        type=int,
        default=None,
        help="Optional limit on number of structures per split to process.",
    )
    parser.add_argument(
        "--neighbor-cutoff",
        type=float,
        default=hdnnp_config.R_CUT,
        help="Cutoff radius (Angstrom) for neighbor-based calculations.",
    )
    parser.add_argument(
        "--max-neighbors",
        type=int,
        default=12,
        help="Maximum number of neighbors to use for strain tensor fitting.",
    )
    return parser.parse_args()


def load_splits(splits_path: Path) -> Dict[str, List[str]]:
    if not splits_path.exists():
        raise FileNotFoundError(f"splits.json not found at {splits_path}")
    with open(splits_path, "r", encoding="utf-8") as fh:
        splits = json.load(fh)
    for key in ("train", "test"):
        if key not in splits:
            raise KeyError(f"Missing '{key}' split in {splits_path}")
    return splits


def build_strain_library(
    processed_dir: Path,
    splits: Mapping[str, List[str]],
    reference_name: Optional[str],
    cutoff: float,
    max_neighbors: int,
) -> Optional[LocalStrainLibrary]:
    library = LocalStrainLibrary(cutoff=cutoff, max_neighbors=max_neighbors)

    seen_names: Set[str] = set()

    def register_candidate(name: str) -> None:
        if name in seen_names:
            return
        seen_names.add(name)
        ref_path = processed_dir / f"{name}.npz"
        if not ref_path.exists():
            print(
                f"[WARN] Strain reference candidate not found: {ref_path}."
            )
            return
        try:
            library.register_from_path(ref_path)
        except Exception as exc:  # pragma: no cover - runtime guard
            print(
                f"[WARN] Failed to register strain reference {ref_path.name}: {exc}"
            )

    if reference_name is not None:
        register_candidate(reference_name)
    elif splits.get("train"):
        register_candidate(splits["train"][0])

    # Prioritise training structures while still supporting additional
    # atom-count classes that may only appear in other splits (e.g. test).
    for split_name in ("train", "test"):
        for name in splits.get(split_name, []):
            register_candidate(name)

    # Register any remaining split entries (if custom split keys are used).
    for split_name, names in splits.items():
        if split_name in {"train", "test"}:
            continue
        for name in names:
            register_candidate(name)

    if not library.has_references:
        print("[WARN] No valid strain references registered; strain analysis will be skipped.")
        return None
    return library


def save_json(data: Mapping[str, object], path: Path) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2, ensure_ascii=False)


def main() -> None:
    args = parse_args()

    processed_dir: Path = args.processed_dir
    splits_path: Path = args.splits_json
    output_dir: Path = args.output_dir
    _ensure_output_dir(output_dir)

    splits = load_splits(splits_path)
    z2element = {int(k): v for k, v in hdnnp_config.Z2ELEMENT.items()}

    strain_library = build_strain_library(
        processed_dir,
        splits,
        args.reference_structure,
        cutoff=args.neighbor_cutoff,
        max_neighbors=args.max_neighbors,
    )

    voronoi_calc = VoronoiVolumeCalculator(z2element)
    if not voronoi_calc.available:
        reason = voronoi_calc.unavailable_reason or (
            "Neither pymatgen nor ASE is available."
        )
        print(f"[WARN] {reason} Voronoi volumes will be skipped.")
    voronoi_failure_reported = False

    predictor: Optional[AtomicEnergyPredictor] = None
    if args.checkpoint_dir is not None:
        try:
            predictor = AtomicEnergyPredictor(args.checkpoint_dir)
        except Exception as exc:  # pragma: no cover - runtime guard
            print(f"[WARN] Failed to initialize atomic energy predictor: {exc}")

    metrics = {
        "voronoi_volume": MetricAccumulator(),
        "local_strain": MetricAccumulator(),
        "atomic_energy": MetricAccumulator(),
        "force_magnitude": MetricAccumulator(),
    }

    summary: Dict[str, Dict[str, Dict[str, float]]] = {"train": {}, "test": {}}

    atomic_energy_notice: Dict[str, bool] = {}

    for split in ("train", "test"):
        entries = splits.get(split, [])
        if args.max_structures is not None:
            entries = entries[: args.max_structures]
        if not entries:
            print(f"[WARN] Split '{split}' is empty. Skipping.")
            continue
        print(f"[INFO] Processing {len(entries)} structures for split '{split}'...")
        for entry in entries:
            npz_path = processed_dir / f"{entry}.npz"
            try:
                struct = load_npz_structure(npz_path)
            except Exception as exc:
                print(f"[WARN] Failed to load {npz_path}: {exc}")
                continue
            positions = struct["R"].astype(float)
            cell = struct["cell"].astype(float)
            Z = struct["Z"].astype(int)
            species_list = map_species(Z, z2element)

            # Force magnitude ------------------------------------------------
            if "F" in struct:
                forces = struct["F"].astype(float)
                if forces.ndim == 2 and forces.shape[1] == 3:
                    norms = np.linalg.norm(forces, axis=1)
                    for atom_idx, value in enumerate(norms):
                        metrics["force_magnitude"].add(split, species_list[atom_idx], float(value))

            # Voronoi volumes -----------------------------------------------
            if voronoi_calc.available:
                try:
                    volumes = voronoi_calc.compute(cell, positions, Z)
                except Exception as exc:
                    if not voronoi_failure_reported:
                        print(
                            f"[WARN] Voronoi computation failed for {npz_path.name}: {exc}. "
                            "Disabling further Voronoi analysis."
                        )
                        voronoi_failure_reported = True
                    voronoi_calc.disable(
                        f"Voronoi analysis disabled after failure: {exc}"
                    )
                    volumes = None
                if volumes is not None:
                    for atom_idx, value in enumerate(volumes):
                        metrics["voronoi_volume"].add(split, species_list[atom_idx], float(value))

            # Local strain --------------------------------------------------
            strains: Optional[np.ndarray] = None
            if strain_library is not None:
                atom_count = positions.shape[0]
                calculator = strain_library.get(atom_count)
                if calculator is None:
                    strain_library.warn_missing(atom_count, npz_path.name)
                else:
                    try:
                        strains = calculator.compute(positions, cell)
                    except Exception as exc:
                        print(f"[WARN] Strain computation failed for {npz_path.name}: {exc}")
                        strains = None
            if strains is not None:
                for atom_idx, value in enumerate(strains):
                    metrics["local_strain"].add(split, species_list[atom_idx], float(value))

            # Atomic energy -------------------------------------------------
            atom_energies: Optional[np.ndarray] = None
            energy_notice_key: Optional[str] = None
            predictor_failed = False
            if predictor is not None:
                try:
                    atom_energies = predictor.predict(positions, Z, cell)
                    energy_notice_key = "predictor"
                except Exception as exc:
                    print(f"[WARN] Atomic energy prediction failed for {npz_path.name}: {exc}")
                    predictor_failed = True

            if atom_energies is None:
                fallback_values, source_key = extract_atomic_energies(struct)
                if fallback_values is not None:
                    atom_energies = fallback_values
                    if source_key == "E":
                        energy_notice_key = "dataset_E"
                    elif source_key is not None:
                        energy_notice_key = f"dataset_{source_key}"
                    else:
                        energy_notice_key = "dataset_unknown"
                    if energy_notice_key not in atomic_energy_notice:
                        if predictor is None:
                            origin_msg = "Using dataset field"
                        elif predictor_failed:
                            origin_msg = "Falling back to dataset field"
                        else:
                            origin_msg = "Using dataset field"
                        if source_key == "E":
                            detail = "uniform per-atom values derived from total energy 'E'"
                        elif source_key is None:
                            detail = "available dataset energy values"
                        else:
                            detail = f"'{source_key}'"
                        print(f"[INFO] {origin_msg} {detail} for atomic energy distribution.")
                        atomic_energy_notice[energy_notice_key] = True

            if atom_energies is not None:
                for atom_idx, value in enumerate(atom_energies):
                    metrics["atomic_energy"].add(split, species_list[atom_idx], float(value))

        # Record summary for the split
        for metric_name, accumulator in metrics.items():
            summary[split][metric_name] = compute_summary(accumulator.per_split.get(split, {}).get("all", []))

    # Save summaries --------------------------------------------------------
    save_json(summary, output_dir / "metric_summary.json")

    # Species-resolved summary
    species_summary: Dict[str, Dict[str, Dict[str, float]]] = {}
    for metric_name, accumulator in metrics.items():
        metric_info: Dict[str, Dict[str, float]] = {}
        for split, per_species in accumulator.per_split.items():
            for species, values in per_species.items():
                key = f"{split}:{species}"
                metric_info[key] = compute_summary(values)
        species_summary[metric_name] = metric_info
    save_json(species_summary, output_dir / "metric_summary_per_species.json")

    # Generate plots --------------------------------------------------------
    plot_histogram(
        metrics["voronoi_volume"].per_split["train"].get("all", []),
        metrics["voronoi_volume"].per_split["test"].get("all", []),
        "Voronoi volume distribution",
        "Voronoi volume (Å³)",
        output_dir / "voronoi_volume_hist.png",
    )
    plot_cdf(
        metrics["voronoi_volume"].per_split["train"].get("all", []),
        metrics["voronoi_volume"].per_split["test"].get("all", []),
        "Voronoi volume CDF",
        "Voronoi volume (Å³)",
        output_dir / "voronoi_volume_cdf.png",
    )

    plot_histogram(
        metrics["local_strain"].per_split["train"].get("all", []),
        metrics["local_strain"].per_split["test"].get("all", []),
        "Local strain (von Mises) distribution",
        "von Mises strain",
        output_dir / "local_strain_hist.png",
    )
    plot_cdf(
        metrics["local_strain"].per_split["train"].get("all", []),
        metrics["local_strain"].per_split["test"].get("all", []),
        "Local strain (von Mises) CDF",
        "von Mises strain",
        output_dir / "local_strain_cdf.png",
    )

    plot_histogram(
        metrics["atomic_energy"].per_split["train"].get("all", []),
        metrics["atomic_energy"].per_split["test"].get("all", []),
        "Atomic energy distribution",
        "Atomic energy (eV)",
        output_dir / "atomic_energy_hist.png",
    )
    plot_cdf(
        metrics["atomic_energy"].per_split["train"].get("all", []),
        metrics["atomic_energy"].per_split["test"].get("all", []),
        "Atomic energy CDF",
        "Atomic energy (eV)",
        output_dir / "atomic_energy_cdf.png",
    )

    plot_histogram(
        metrics["force_magnitude"].per_split["train"].get("all", []),
        metrics["force_magnitude"].per_split["test"].get("all", []),
        "Force magnitude distribution",
        "|F| (eV/Å)",
        output_dir / "force_magnitude_hist.png",
    )
    plot_cdf(
        metrics["force_magnitude"].per_split["train"].get("all", []),
        metrics["force_magnitude"].per_split["test"].get("all", []),
        "Force magnitude CDF",
        "|F| (eV/Å)",
        output_dir / "force_magnitude_cdf.png",
    )

    # Write textual report --------------------------------------------------
    report_lines = ["Local environment comparison report", "=" * 40, ""]
    for split in ("train", "test"):
        report_lines.append(f"Split: {split}")
        for metric_name, summary_data in summary[split].items():
            report_lines.append(f"  {metric_name}:")
            if summary_data.get("count", 0) == 0:
                report_lines.append("    (no data)")
                continue
            for key, value in summary_data.items():
                report_lines.append(f"    {key:>7}: {value}")
        report_lines.append("")
    (output_dir / "report.txt").write_text("\n".join(report_lines), encoding="utf-8")
    print(f"[INFO] Analysis completed. Results saved to {output_dir}")


if __name__ == "__main__":
    main()