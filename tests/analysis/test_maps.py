"""Fit each algorithm on fabricated features and place new galaxies on the fixed result."""

import numpy as np
import pytest

from manifoldcloud.analysis.maps import (
    FittedMap,
    SOMConfig,
    TSNEConfig,
    UMAPConfig,
    _winners,
    fit_som,
    fit_tsne,
    fit_umap,
)


def sample(rows: int) -> np.ndarray:
    """Return fabricated scaled features."""
    return np.random.default_rng(42).standard_normal((rows, 27), dtype=np.float32)


def fitted(name: str) -> FittedMap:
    """Fit one algorithm. At 4,096 rows UMAP builds the same kind of search index as at full size."""
    if name == "umap":
        return fit_umap(sample(4096), UMAPConfig(), np.zeros(4096))
    if name == "som":
        return fit_som(sample(192), SOMConfig())
    return fit_tsne(sample(192), TSNEConfig(n_components=int(name[-1]), perplexity=10))


@pytest.mark.parametrize("name", ["umap", "tsne2", "tsne3", "som"])
def test_placing_galaxies_leaves_the_fit_unchanged(name: str) -> None:
    """The same batch lands in the same place again, also after another batch was placed."""
    model = fitted(name)
    frame = np.array(getattr(model.model, "embedding_", model.model))
    query = sample(300)[-71:]
    first = model.transform(query)
    model.transform(query[-1:])
    np.testing.assert_array_equal(model.transform(query), first)
    after = np.array(getattr(model.model, "embedding_", model.model))
    np.testing.assert_array_equal(after, frame)
    assert first.shape == {"som": (71,), "tsne3": (71, 3)}.get(name, (71, 2))
    assert np.isfinite(first).all()


def test_every_galaxy_joins_its_nearest_prototype() -> None:
    """The cell of a galaxy is the prototype at the smallest distance in the 27 features."""
    som, query = fitted("som"), sample(260)[192:]
    distance = np.linalg.norm(som.model[None].astype(np.float64) - query[:, None], axis=2)
    np.testing.assert_array_equal(som.transform(query), distance.argmin(axis=1))


def test_winners_preserve_first_ties_across_large_grid_batches() -> None:
    """Check assignments either side of the 512-row block boundary on a 64 by 64 map."""
    codebook = np.zeros((4096, 5), dtype=np.float32)
    codebook[-2:] = 1
    data = np.zeros((515, 5), dtype=np.float32)
    data[511:514] = 1
    labels = _winners(data, codebook)
    np.testing.assert_array_equal(labels, np.where(data[:, 0], 4094, 0))


def test_somoclu_preserves_the_random_state_and_repeats() -> None:
    """The PCA start is fixed and its seed does not change later random draws."""
    before = np.random.get_state()
    first = fitted("som")
    after = np.random.get_state()
    np.testing.assert_array_equal(before[1], after[1])
    assert before[2:] == after[2:]
    np.testing.assert_array_equal(first.model, fitted("som").model)


def test_settings_that_the_libraries_accept_silently_are_refused() -> None:
    """One SOM epoch gives NaN prototypes, and UMAP takes any label weight."""
    with pytest.raises(ValueError, match="two epochs"):
        SOMConfig(epochs=1)
    with pytest.raises(ValueError, match="between 0 and 1"):
        UMAPConfig(label_weight=1.5)
