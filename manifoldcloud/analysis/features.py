"""Build the 27 photometric features of each galaxy and scale them with one set of constants."""

from itertools import combinations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from manifoldcloud.catalogue.harmonise import BANDS, MAG_COLUMNS

# Catalogue columns of the observed magnitudes and of their errors in ugrizy order. noise.OBSERVED_COLUMNS holds the same names with magnitude and error alternating.
MAGNITUDE_COLUMNS = [f"{column}_obs" for column in MAG_COLUMNS]
ERROR_COLUMNS = [f"{column}_err" for column in MAG_COLUMNS]
# Every pair of bands with the earlier band first: u-g, u-r, u-i, u-z, u-y, g-r and so on to z-y.
COLOUR_PAIRS = tuple(combinations(BANDS, 2))
FEATURE_NAMES = (
    *MAGNITUDE_COLUMNS,
    *ERROR_COLUMNS,
    *(f"{first}-{second}" for first, second in COLOUR_PAIRS),
)


def build_features(
    magnitudes: ArrayLike,
    errors: ArrayLike,
) -> NDArray[np.float64]:
    """Join six magnitudes, six errors and all fifteen colours into one feature matrix.

    Arguments
    ---------
    magnitudes : numpy.typing.ArrayLike
        Observed magnitudes in mag in ugrizy order, shape (rows, 6).
    errors : numpy.typing.ArrayLike
        Magnitude errors in mag in the same order, shape (rows, 6).

    Returns
    -------
    numpy.typing.NDArray[numpy.float64]
        The feature matrix, shape (rows, 27), with the columns of FEATURE_NAMES.

    Raises
    ------
    ValueError
        An input does not have shape (rows, 6), the two inputs differ in rows, or a value is not finite.

    Notes
    -----
    Columns 0 to 5 are the magnitudes, 6 to 11 the errors and 12 to 26 the colours, each the earlier band minus the later band. The inputs enter unchanged, so a magnitude stored at its detection limit keeps that value and its error. The colours are differences of float64 values, which makes a sum such as (u-g) + (g-r) agree with u-r to rounding. Every colour is a combination of magnitude columns, so the matrix has rank at most 12.
    """
    magnitudes = np.asarray(magnitudes, dtype=np.float64)
    errors = np.asarray(errors, dtype=np.float64)
    bands = len(BANDS)
    for name, values in (("magnitudes", magnitudes), ("errors", errors)):
        if values.ndim != 2 or values.shape[1] != bands:
            raise ValueError(
                f"The {name} need shape (rows, {bands}) in the order "
                f"{''.join(BANDS)}, not {values.shape}."
            )
        if not np.isfinite(values).all():
            raise ValueError(f"The {name} hold values that are not finite.")
    if len(magnitudes) != len(errors):
        raise ValueError(
            f"There are {len(magnitudes)} rows of magnitudes and "
            f"{len(errors)} rows of errors."
        )
    
    features = np.empty((len(magnitudes), len(FEATURE_NAMES)), dtype=np.float64)
    features[:, :bands] = magnitudes
    features[:, bands:2 * bands] = errors
    for column, (first, second) in enumerate(COLOUR_PAIRS, start=2 * bands):
        features[:, column] = (
            magnitudes[:, BANDS.index(first)] - magnitudes[:, BANDS.index(second)]
        )
    return features


def fit_scaler(
    features: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Measure the mean and the standard deviation of every feature of the training galaxies.

    Arguments
    ---------
    features : numpy.ndarray
        Features of the training galaxies, shape (rows, columns).

    Returns
    -------
    tuple[numpy.ndarray, numpy.ndarray]
        The mean and the standard deviation of each column. The latter divides by the number of rows.
    """
    return features.mean(axis=0), features.std(axis=0)


def apply_scaler(
    features: NDArray[np.float64], mean: NDArray[np.float64], std: NDArray[np.float64]
) -> NDArray[np.float32]:
    """Subtract the fitted means and divide by the fitted standard deviations.

    Arguments
    ---------
    features : numpy.ndarray
        Features of any sample, shape (rows, columns).
    mean, std : numpy.ndarray
        Constants of the training galaxies from fit_scaler.

    Returns
    -------
    numpy.ndarray
        Scaled features as float32, the type that every algorithm receives. Another sample keeps its own offsets and spreads.
    """
    return ((features - mean) / std).astype(np.float32)
