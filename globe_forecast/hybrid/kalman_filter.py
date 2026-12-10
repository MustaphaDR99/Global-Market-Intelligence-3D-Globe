"""
Kalman filter stage of the hybrid forecasting pipeline.

Denoises the observed closing-price series in to a filtered latent level
estimate using a local-level (random-walk+noise) state-space model. Concretly:

State : x_t = x_t(t-1) + w_t,   w_t ~ N(0, Q)
Observation: y_t = x_t + v_t,   v_t ~ N(0, Q)

x_t here is the unobserved "true" price level; y_t is the observed close.
Q and R, the noises, are estimated by maximum likelihood on each training window via statsmodels.
"""


from __future__ import annotations
import pandas as pd
from statsmodels.tsa.statespace.structural import UnobservedComponents

from globe_forecast.models.base import PriceSeries

class KalmanLocalLevelFilter:

    def __init__(self) -> None:
        self._fitted_model = None
        self._city: str | None = None

    def fit_transform(self, train_prices: PriceSeries) -> PriceSeries:
        """
        Fit the local-level model on train_prices via MLE, and return a new PriceSeries holding
        the filtered state estimate x_hat(t|t) for every day in the training window.
        """

        values_only = train_prices.prices.reset_index(drop=True)
        model = UnobservedComponents(values_only, level="local level")
        self._fitted_model = model.fit(disp=False) #MLE fit of Q and R
        self._city = train_prices.city

        # filtered_sate has shape (k_states, nobs); local level has 1 state (row 0)
        filtered_values = self._fitted_model.filtered_state[0]
        filtered_series = pd.Series(filtered_values, index=train_prices.prices.index)

        return PriceSeries(city=train_prices.city, prices=filtered_series)

    @property
    def estimated_q(self) -> float:
        """Process noise variance Q = how much the true level drifts day to day"""
        return float(self._fitted_model.params["sigma2.level"])

    @property
    def estimated_r(self) -> float:
        """Measurement noise variance R = how noisy the observed close is around the true level"""
        return float(self._fitted_model.params["sigma2.irregular"])