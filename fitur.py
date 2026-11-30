"""Feature engineering for the raw wine cultivar measurements."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted


WINE_FEATURES: tuple[str, ...] = (
    "alcohol",
    "malic_acid",
    "ash",
    "alcalinity_of_ash",
    "magnesium",
    "total_phenols",
    "flavanoids",
    "nonflavanoid_phenols",
    "proanthocyanins",
    "color_intensity",
    "hue",
    "od280_od315_of_diluted_wines",
    "proline",
)


class WineFeatureEngineer(BaseEstimator, TransformerMixin):
    """Create a phenol ratio from the 13 raw wine measurements.

    The dataset's ``flavanoids`` and ``total_phenols`` are strongly correlated
    (r=0.8646). Keeping ``total_phenols`` and its ratio with ``flavanoids``
    preserves the original flavanoid value while replacing that redundant
    column; this transformer learns no data-dependent statistics.
    """

    ratio_feature_name = "flavanoids_to_total_phenols"

    def fit(
        self, X: pd.DataFrame | np.ndarray, y: Any = None
    ) -> WineFeatureEngineer:
        """Validate the raw feature schema without fitting data statistics."""
        frame = self._as_frame(X)
        self.feature_names_in_ = np.asarray(frame.columns, dtype=object)
        self.n_features_in_ = frame.shape[1]
        return self

    def transform(self, X: pd.DataFrame | np.ndarray) -> pd.DataFrame:
        """Add the phenol ratio and remove the redundant flavanoids column."""
        check_is_fitted(self, attributes=["feature_names_in_", "n_features_in_"])
        frame = self._as_frame(X)
        if not np.array_equal(
            frame.columns.to_numpy(dtype=object), self.feature_names_in_
        ):
            raise ValueError("Input columns must match the order used during fit.")

        denominator = frame["total_phenols"]
        if denominator.eq(0).any():
            raise ValueError(
                "'total_phenols' must be non-zero to calculate the flavanoids ratio."
            )

        frame[self.ratio_feature_name] = frame["flavanoids"] / denominator
        return frame.drop(columns=["flavanoids"])

    def get_feature_names_out(
        self, input_features: np.ndarray | None = None
    ) -> np.ndarray:
        """Return names of the engineered output columns."""
        check_is_fitted(self, attributes=["feature_names_in_"])
        if input_features is not None and not np.array_equal(
            np.asarray(input_features, dtype=object), self.feature_names_in_
        ):
            raise ValueError("input_features must match the columns used during fit.")

        output_features = [
            feature
            for feature in self.feature_names_in_
            if feature != "flavanoids"
        ]
        output_features.append(self.ratio_feature_name)
        return np.asarray(output_features, dtype=object)

    @staticmethod
    def _as_frame(X: pd.DataFrame | np.ndarray) -> pd.DataFrame:
        if isinstance(X, pd.DataFrame):
            if X.columns.has_duplicates or set(X.columns) != set(WINE_FEATURES):
                raise ValueError(
                    "Expected exactly the 13 raw wine feature columns; "
                    "exclude the 'kultivar' target."
                )
            frame = X.copy()
        else:
            values = np.asarray(X)
            if values.ndim != 2 or values.shape[1] != len(WINE_FEATURES):
                raise ValueError(
                    f"Expected a 2D array with {len(WINE_FEATURES)} raw features."
                )
            frame = pd.DataFrame(values, columns=WINE_FEATURES)

        try:
            frame = frame.apply(pd.to_numeric, errors="raise").astype(float)
        except (TypeError, ValueError) as error:
            raise ValueError("All raw wine features must be numeric.") from error

        if not np.isfinite(frame.to_numpy()).all():
            raise ValueError(
                "Raw wine features must not contain missing or infinite values."
            )
        return frame
