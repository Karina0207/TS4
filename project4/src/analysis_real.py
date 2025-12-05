import numpy as np
import pandas as pd

from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.stattools import adfuller, acf

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA


def stl_decompose(x: pd.Series, period: int = 12):
    p = period
    if len(x) < 2 * period:
        p = max(2, min(period, len(x) // 2))
    return STL(x, period=p, robust=True).fit(), p


def ts_properties(x: pd.Series, period: int = 12) -> dict:
    x = x.astype(float).copy()
    stl, used_period = stl_decompose(x, period=period)

    resid = stl.resid.values
    seas = stl.seasonal.values
    trend = stl.trend.values

    var_resid = float(np.var(resid))
    var_resid_seas = float(np.var(resid + seas))
    seasonal_strength = 0.0 if var_resid_seas == 0 else max(0.0, 1.0 - var_resid / var_resid_seas)

    var_resid_trend = float(np.var(resid + trend))
    trend_strength = 0.0 if var_resid_trend == 0 else max(0.0, 1.0 - var_resid / var_resid_trend)

    try:
        adf_p = float(adfuller(x.values, autolag="AIC")[1])
    except Exception:
        adf_p = float("nan")

    ac = acf(x.values, nlags=min(12, len(x) - 1), fft=False)
    acf1 = float(ac[1]) if len(ac) > 1 else float("nan")

    slope = float(np.polyfit(np.arange(len(trend)), trend, 1)[0]) if len(trend) > 1 else float("nan")

    return {
        "n": int(len(x)),
        "mean": float(np.mean(x.values)),
        "std": float(np.std(x.values)),
        "acf1": acf1,
        "adf_p": adf_p,
        "seasonal_strength": float(seasonal_strength),
        "trend_strength": float(trend_strength),
        "trend_slope": slope,
        "period_used": int(used_period),
    }


def cluster_by_features(pivot: pd.DataFrame, k: int = 3) -> pd.DataFrame:
    rows = []
    for col in pivot.columns:
        props = ts_properties(pivot[col])
        props["series"] = col
        rows.append(props)
    feat = pd.DataFrame(rows).set_index("series")

    X = feat[["mean", "std", "seasonal_strength", "acf1", "trend_slope"]].values
    Xs = StandardScaler().fit_transform(X)

    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    feat["cluster_features"] = km.fit_predict(Xs)
    return feat


def cluster_by_shape(pivot: pd.DataFrame, k: int = 3):
    mat = pivot.T.values
    X = StandardScaler().fit_transform(mat)

    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = km.fit_predict(X)

    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(X)

    return labels, coords
