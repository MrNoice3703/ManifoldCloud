"""Fit a SOM, a UMAP or a t-SNE on the training galaxies and place new galaxies on it."""

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits

_JOBS = 8


@dataclass(frozen=True)
class SOMConfig:
    """Train a square, flat SOM of rectangular cells whose neighbourhood shrinks from half the side to one cell."""
    
    side: int = 32
    epochs: int = 10
    pca_seed: int = 42
    
    def __post_init__(self) -> None:
        """Refuse a single epoch, for which Somoclu returns NaN without an error."""
        if self.epochs < 2:
            raise ValueError("A SOM needs at least two epochs.")


@dataclass(frozen=True)
class UMAPConfig:
    """Set the neighbours, the packing and the supervision of a UMAP.

    With a label_weight the fit is supervised: galaxies of similar redshift are also drawn together. The weight runs from 0, which follows the photometry alone, to 1, which follows the redshifts alone.
    """
    
    n_components: int = 2
    n_neighbors: int = 30
    min_dist: float = 0.1
    random_state: int = 3
    label_weight: float | None = None
    
    def __post_init__(self) -> None:
        """Refuse a weight outside 0 to 1, which UMAP accepts without an error."""
        if self.label_weight is not None and not 0 <= self.label_weight <= 1:
            raise ValueError("label_weight must lie between 0 and 1.")


@dataclass(frozen=True)
class TSNEConfig:
    """Set the dimensions and the perplexity of a t-SNE."""
    
    n_components: int = 2
    perplexity: float = 30
    random_state: int = 5


def _winners(
    data: NDArray[np.float32], codebook: NDArray[np.float32]
) -> NDArray[np.int64]:
    """Return row-major neuron numbers, taking the first neuron in a tie.

    Arguments
    ---------
    data : numpy.ndarray
        Scaled input features with one galaxy per row.
    codebook : numpy.ndarray
        SOM prototypes in the same feature space, ordered by map row and then column.

    Returns
    -------
    numpy.ndarray
        Zero-based index of the closest prototype in Euclidean distance for each galaxy.
    """
    labels = np.empty(len(data), dtype=np.int64)
    # Keep the float64 distance matrix near 16 MiB even when the map grows.
    rows = max(1, (16 * 1024**2) // (8 * len(codebook)))
    for start in range(0, len(data), rows):
        block = slice(start, start + rows)
        labels[block] = cdist(
            data[block], codebook, metric="sqeuclidean"
        ).argmin(axis=1)
    return labels


@dataclass
class FittedMap:
    """Fitted UMAP or t-SNE, or the prototypes of a SOM, with the settings used to place galaxies."""
    
    method: str
    model: Any
    settings: dict[str, Any]
    
    def transform(self, features: NDArray[np.float32]) -> NDArray:
        """Return the coordinates in a UMAP or t-SNE, or the cell of a SOM, for each galaxy.

        Arguments
        ---------
        features : numpy.ndarray
            One batch of galaxies, scaled with the constants of the training galaxies.

        Returns
        -------
        numpy.ndarray
            Coordinates of shape (rows, n_components) or cell numbers of shape (rows,), in input order.
        """
        if self.method == "somoclu":
            return _winners(features, self.model)
        with threadpool_limits(limits={"blas": 1, "openmp": self.settings["threads"]}):
            return np.asarray(
                self.model.transform(features, **self.settings["transform"])
            )


def fit_umap(
    data: NDArray[np.float32], config: UMAPConfig, redshifts: NDArray[np.float64]
) -> FittedMap:
    """Fit a UMAP, supervised by the redshifts if the settings hold a label_weight.

    Arguments
    ---------
    data : numpy.ndarray
        Scaled features of the training galaxies.
    config : UMAPConfig
        Settings of the UMAP.
    redshifts : numpy.ndarray
        Redshifts of the same galaxies. An unsupervised fit does not receive them.

    Returns
    -------
    FittedMap
        Fitted UMAP.

    Notes
    -----
    The layout starts from the first principal components. UMAP's own default, the spectral start, needs a workspace of about √N × N numbers: an estimated 8 GiB for a quarter of the Diffsky gold galaxies.
    """
    from umap import UMAP
    
    supervision = {}
    if config.label_weight is not None:
        supervision = dict(target_metric="l2", target_weight=config.label_weight)
    with threadpool_limits(limits=1):
        model = UMAP(
            n_components=config.n_components, n_neighbors=config.n_neighbors,
            min_dist=config.min_dist, n_epochs=200, init="pca",
            compatibility_layout=True, n_jobs=1, random_state=config.random_state,
            **supervision,
        ).fit(data, y=redshifts if supervision else None)
    return FittedMap("umap", model, {"threads": 1, "transform": {}})


def fit_tsne(data: NDArray[np.float32], config: TSNEConfig) -> FittedMap:
    """Fit a t-SNE and fix its origin, so that placing galaxies leaves it unchanged.

    Arguments
    ---------
    data : numpy.ndarray
        Scaled features of the training galaxies.
    config : TSNEConfig
        Settings of the t-SNE.

    Returns
    -------
    FittedMap
        Fitted t-SNE with its neighbour search.
    """
    from openTSNE import TSNE
    from openTSNE.nearest_neighbors import Annoy
    
    solver = "fft" if config.n_components == 2 else "bh"
    # Keep the seeded Annoy tree construction serial even with a threaded FFT.
    neighbours = Annoy(
        data, k=int(3 * config.perplexity), metric="euclidean", n_jobs=1,
        random_state=config.random_state, knn_kwargs={"n_trees": 50},
    )
    with threadpool_limits(limits={"blas": 1, "openmp": _JOBS}):
        model = TSNE(
            n_components=config.n_components, perplexity=config.perplexity,
            neighbors=neighbours, negative_gradient_method=solver, n_jobs=_JOBS,
            random_state=config.random_state,
        ).fit(data)
        # Transform recentres the embedding in place. Remove the shift up front and settle roundoff before the first placement.
        model -= (model.max(axis=0) + model.min(axis=0)) / 2
        if solver == "fft":
            model.prepare_interpolation_grid()
        else:
            model -= (model.max(axis=0) + model.min(axis=0)) / 2
    transform = dict(perplexity=5, k=25, initialization="median", n_iter=250,
                     learning_rate=0.1, exaggeration=1.5, early_exaggeration_iter=0)
    return FittedMap("opentsne", model, {"threads": _JOBS, "transform": transform})


def fit_som(data: NDArray[np.float32], config: SOMConfig) -> FittedMap:
    """Train a square SOM and keep its prototypes, from which galaxies find their cell.

    Arguments
    ---------
    data : numpy.ndarray
        Scaled features of the training galaxies.
    config : SOMConfig
        Settings of the SOM.

    Returns
    -------
    FittedMap
        One prototype per cell in row-major order.
    """
    from somoclu import Somoclu
    
    model = Somoclu(
        config.side, config.side, initialization="pca", compactsupport=False
    )
    # Somoclu's randomized PCA uses NumPy's legacy random state. Restore it after this serial fit so the caller's sampling remains independent.
    state = np.random.get_state()
    try:
        np.random.seed(config.pca_seed)
        with threadpool_limits(limits={"blas": 1, "openmp": _JOBS}):
            model.train(
                data, epochs=config.epochs, radius0=config.side / 2, radiusN=1,
                scale0=0.1, scaleN=0.01,
            )
    finally:
        np.random.set_state(state)
    codebook = model.codebook.reshape(config.side**2, data.shape[1]).copy()
    return FittedMap("somoclu", codebook, {})
