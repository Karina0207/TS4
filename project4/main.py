import os

from src.io_utils import load_dataset, to_monthly_series, ensure_dir
from src.plots import (
    plot_series,
    plot_stl,
    plot_corr_heatmap,
    plot_country_series,
    plot_pca_labels,
    plot_real_vs_synth,
)
from src.analysis_real import ts_properties, cluster_by_features, cluster_by_shape
from src.synth import synth_from_stl


def main():
    base = os.path.dirname(os.path.abspath(__file__))
    data_path = os.path.join(base, "data", "Data_Set_7.xlsx")
    plots_dir = os.path.join(base, "plots_l4")
    res_dir = os.path.join(base, "results_l4")

    ensure_dir(plots_dir)
    ensure_dir(res_dir)

    df = load_dataset(data_path)

    total, pivot, top_groups = to_monthly_series(
        df, group_col="CustomerCountry", value_col="Revenue", top_n=6
    )
    total.name = "Revenue_total"

    plot_series(total, "Total Revenue per Month (Data_Set_7)", os.path.join(plots_dir, "01_total_revenue.png"))
    plot_stl(total, "Total Revenue", os.path.join(plots_dir, "02_stl_decomposition_total.png"), period=12)

    for col in pivot.columns:
        plot_country_series(pivot[col], col, os.path.join(plots_dir, f"03_{col}_monthly.png"))

    plot_corr_heatmap(pivot, "Correlation: Monthly Revenue (Top Countries)", os.path.join(plots_dir, "04_corr_heatmap.png"))

    props_rows = [{"series": "TOTAL", **ts_properties(total, period=12)}]
    for col in pivot.columns:
        props_rows.append({"series": col, **ts_properties(pivot[col], period=12)})

    import pandas as pd
    props_df = pd.DataFrame(props_rows)
    props_df.to_excel(os.path.join(res_dir, "properties.xlsx"), index=False)

    feat_clusters = cluster_by_features(pivot, k=3)
    feat_clusters.to_excel(os.path.join(res_dir, "clusters_by_features.xlsx"))

    labels_shape, coords = cluster_by_shape(pivot, k=3)
    pd.DataFrame({"series": pivot.columns, "cluster_shape": labels_shape}).to_excel(
        os.path.join(res_dir, "clusters_by_shape.xlsx"), index=False
    )
    plot_pca_labels(pivot.columns, coords, labels_shape, "Clustering by shape (PCA projection)",
                    os.path.join(plots_dir, "05_clusters_pca.png"))

    synth_list, used_period = synth_from_stl(total, period=12, n_synth=3, seed=42)
    plot_real_vs_synth(
        total,
        synth_list,
        f"Real vs Synthetic (STL + bootstrap residuals, period={used_period})",
        os.path.join(plots_dir, "06_real_vs_synth.png"),
    )

    comp_rows = [{"series": "REAL_TOTAL", **ts_properties(total, period=12)}]
    for s in synth_list:
        comp_rows.append({"series": s.name.upper(), **ts_properties(s, period=12)})
    pd.DataFrame(comp_rows).to_excel(os.path.join(res_dir, "synthetic_vs_real.xlsx"), index=False)

    print("DONE")
    print("Top countries:", top_groups)
    print("Plots:", plots_dir)
    print("Tables:", res_dir)


if __name__ == "__main__":
    main()
