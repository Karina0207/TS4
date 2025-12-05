import numpy as np
import pandas as pd

from statsmodels.tsa.seasonal import STL


def stl_decompose(x: pd.Series, period: int = 12):
    p = period
    if len(x) < 2 * period:
        p = max(2, min(period, len(x) // 2))
    return STL(x, period=p, robust=True).fit(), p


def synth_from_stl(x: pd.Series, period: int = 12, n_synth: int = 3, seed: int = 42):
    stl, used_period = stl_decompose(x, period=period)
    rng = np.random.default_rng(seed)

    trend = stl.trend.values
    seas = stl.seasonal.values
    resid = stl.resid.values

    synth = []
    for i in range(n_synth):
        boot = rng.choice(resid, size=len(resid), replace=True)
        y = trend + seas + boot
        synth.append(pd.Series(y, index=x.index, name=f"synth_{i+1}"))

    return synth, used_period
