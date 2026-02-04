from typing import Iterable, Optional, Union

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.utils.validation import check_is_fitted
from imblearn.under_sampling import TomekLinks


class FraudDetector(BaseEstimator, ClassifierMixin):

    def __init__(self, random_state: int = 39, n_jobs: Optional[int] = None):
        self.random_state = random_state
        self.n_jobs = n_jobs
        self._model_ = RandomForestClassifier(
            n_estimators=500,
            n_jobs=self.n_jobs,
            random_state=self.random_state,
        )

    def fit(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        y: Union[np.ndarray, pd.Series],
        sample_weight: Optional[Iterable[float]] = None,
    ):
        """
        Fit the model using a training X and y.

        Parameters:
        -----------
        X (np.ndarray | pd.DataFrame): The training data
        y (np.ndarray | pd.Series): The corresponding targets
        sample_weight (iterable): Sample class weights (default=None)
        """

        X_balanced, y_balanced = self._handle_imbalance(X, y) # you can modify the parameters here if needed
        if sample_weight is None:
            self._model_.fit(X_balanced, y_balanced)
        else:
            self._model_.fit(X_balanced, y_balanced, sample_weight=sample_weight)
        return self

    def predict(self, X: Union[np.ndarray, pd.DataFrame]) -> np.ndarray:
        """Predict the outcome from data X."""
        check_is_fitted(self, "_model_")
        return self._model_.predict(X)

    def fit_predict(
        self, X: Union[np.ndarray, pd.DataFrame], y: Union[np.ndarray, pd.Series]
    ) -> np.ndarray:
        """
        Fit the model using a training X and y, and predict the outcome using
        X. Note that this would give the predicted labels during training.
        """
        return self.fit(X, y).predict(X)

    #### START MODIFY THIS METHOD
    #### Ensure docstrings and missing type annotations are found in this
    #### method.
    #### You can modify the parameters here, but ensure that these are reflected
    #### within the fit method
    def _handle_imbalance(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        y: Union[np.ndarray, pd.Series]
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Handle class imbalance in the dataset using Tomek Links undersampling.

        This method removes Tomek links (borderline majority class samples
        that are nearest neighbors to minority class samples), which helps
        clean class boundaries and reduce class overlap.

        Parameters
        ----------
        X : np.ndarray | pd.DataFrame
            Feature matrix of shape (n_samples, n_features).
        y : np.ndarray | pd.Series
            Target labels of shape (n_samples,).

        Returns
        -------
        X_resampled : np.ndarray
            Resampled feature matrix after applying Tomek Links.
        y_resampled : np.ndarray
            Resampled target array aligned with X_resampled.
        """
        Tomek = TomekLinks()
        X_resampled, y_resampled = Tomek.fit_resample(X, y)
        return X_resampled, y_resampled

    #### END MODIFY THIS METHOD

    ### CREATE HELPER METHODS IF NEEDED FOR  _handle_imbalance METHOD
    ### NOTE THAT THE METHODS YOU CREATE SHOULD START WITH AN UNDERSCORE (_)
