import pandas as pd
import matplotlib.pyplot as plt

from statsmodels.tsa.seasonal import STL


def stl_decompose(x: pd.Series, period: int = 12):
    p = period
    if len(x) < 2 * period:
        p = max(2, min(period, len(x) // 2))
    return STL(x, period=p, robust=True).fit(), p


def plot_series(x: pd.Series, title: str, out_png: str):
    plt.figure(figsize=(10, 5))
    plt.plot(x.index, x.values)
    plt.title(title)
    plt.xlabel("Month")
    plt.ylabel(x.name if x.name else "Value")
    plt.tight_layout()
    plt.savefig(out_png, dpi=160)
    plt.close()


def plot_country_series(x: pd.Series, country: str, out_png: str):
    s = x.copy()
    s.name = f"Revenue_{country}"
    plot_series(s, f"Monthly Revenue: {country}", out_png)


def plot_stl(x: pd.Series, title: str, out_png: str, period: int = 12):
    stl, used_period = stl_decompose(x, period=period)
    fig, axs = plt.subplots(4, 1, figsize=(10, 8), sharex=True)

    axs[0].plot(x.index, x.values)
    axs[0].set_title(f"{title}: Observed")

    axs[1].plot(x.index, stl.trend.values)
    axs[1].set_title(f"Trend (STL, period={used_period})")

    axs[2].plot(x.index, stl.seasonal.values)
    axs[2].set_title("Seasonal")

    axs[3].plot(x.index, stl.resid.values)
    axs[3].set_title("Residual")

    plt.tight_layout()
    plt.savefig(out_png, dpi=160)
    plt.close()


def plot_corr_heatmap(df_mat: pd.DataFrame, title: str, out_png: str):
    corr = df_mat.corr()
    plt.figure(figsize=(7, 6))
    plt.imshow(corr.values, aspect="auto")
    plt.xticks(range(len(corr.columns)), corr.columns, rotation=45, ha="right")
    plt.yticks(range(len(corr.index)), corr.index)
    plt.title(title)
    plt.colorbar()
    plt.tight_layout()
    plt.savefig(out_png, dpi=160)
    plt.close()


def plot_pca_labels(index_names, coords, labels, title: str, out_png: str):
    plt.figure(figsize=(7, 6))
    for i, name in enumerate(index_names):
        plt.scatter(coords[i, 0], coords[i, 1])
        plt.text(coords[i, 0], coords[i, 1], str(name))
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out_png, dpi=160)
    plt.close()


def plot_real_vs_synth(real: pd.Series, synth_list, title: str, out_png: str):
    plt.figure(figsize=(10, 6))
    plt.plot(real.index, real.values, label="real")
    for s in synth_list:
        plt.plot(s.index, s.values, label=s.name, alpha=0.85)
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_png, dpi=160)
    plt.close()
