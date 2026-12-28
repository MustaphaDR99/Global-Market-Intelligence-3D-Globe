"""
Control model: Kalman -> ARIMA -> constant volatility -> Monte Carlo

It is identical to HybridKalmanGarchMC except for the volatility model.
Used to deduce any difference in score between the two. Any difference comes from
GJR-GARCH and nothing else.
"""



from globe_forecast.hybrid.constant_volatility import ConstantVolatilityModel
from globe_forecast.hybrid.kalman_garch_mc import HybridKalmanGarchMC


class ControlKalmanArimaMC(HybridKalmanGarchMC):
    """The hybrid pipeline with GJR-GARCH removed"""
    
    def _build_volatility_model(self) -> ConstantVolatilityModel:
        return ConstantVolatilityModel()