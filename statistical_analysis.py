import argparse
from pathlib import Path

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.patches import Rectangle
from scipy import stats

DATASETS = ["adult", "default", "shoppers", "paysim"]
LATENT_VARIANT_SUFFIX = {"adult": "G", "shoppers": "F", "default": "G", "paysim": "I"}
CORESET_VARIANT_SUFFIX = {"adult": "G", "shoppers": "F", "default": "H", "paysim": "I"}
MODELS = ["logreg", "mlp", "naive_bayes", "rf", "svc", "xgb"]
SEEDS = [5, 6, 7, 8, 9]
IPC_VALUES = list(range(10, 101, 10))
SELECTOR_METHODS = ["k-means", "ag"]
METRIC = "test_balanced"
ALPHA = 0.05
NEMENYI_Q_ALPHA_K5 = 2.728

METHOD_ORDER = [
    "CorVAE-Latent",
    "CorVAE-Reconstructed",
    "MLP-VAE-Latent",
    "MLP-VAE-Reconstructed",
    "Coreset Only",
]
METHOD_DISPLAY_NAMES = {
    "CorVAE-Latent": "CorVAE (Latent)",
    "CorVAE-Reconstructed": "CorVAE (Reconstructed)",
    "MLP-VAE-Latent": "MLP-VAE (Latent)",
    "MLP-VAE-Reconstructed": "MLP-VAE (Reconstructed)",
    "Coreset Only": "Coreset Only",
}

ABLATION_IPC_VALUES = [10, 50, 100]
ABLATION_MODEL_ORDER = ["xgb", "rf", "svc", "logreg", "mlp", "naive_bayes"]
ABLATION_MODEL_LABELS = {
    "xgb": "XGBoost",
    "rf": "RF",
    "svc": "SVC",
    "logreg": "LogReg",
    "mlp": "MLP",
    "naive_bayes": "NB",
}
ABLATION_DATASET_LABELS = {
    "adult": "Adult",
    "default": "Default",
    "shoppers": "Shoppers",
    "paysim": "PaySim",
}
MISSING_COMBINATIONS = {("paysim", "svc")}

IPC_GROUPINGS = {
    "all IPC": IPC_VALUES,
    "IPC 10-40": [10, 20, 30, 40],
    "IPC 50-100": [50, 60, 70, 80, 90, 100],
}

PAIRWISE_COMPARISONS = [
    ("CorVAE-Latent", "Coreset Only"),
    ("CorVAE-Reconstructed", "Coreset Only"),
]

NOT_AVAILABLE_COLOR = "#5E35B1"


def read_variant_metrics(results_dir, dataset, variant_name):
    path = Path(results_dir) / f"checkpoint_{dataset}_{variant_name}" / "metrics.csv"
    metrics = pd.read_csv(path)
    metrics = metrics.dropna(subset=["seed", "IPC"])
    metrics = metrics.astype({"seed": int, "IPC": int})
    keep = (
        metrics["model"].isin(MODELS)
        & metrics["seed"].isin(SEEDS)
        & metrics["IPC"].isin(IPC_VALUES)
    )
    return metrics.loc[keep]


def extract_method_rows(metrics, method_name, space, selectors, dataset):
    rows = metrics[(metrics["space"] == space) & metrics["method"].isin(selectors)]
    rows = rows[["model", "method", "IPC", "seed", METRIC]].rename(
        columns={"method": "selector", METRIC: "balanced_accuracy"}
    )
    rows.insert(0, "method_name", method_name)
    rows.insert(0, "dataset", dataset)
    return rows


def collect_dataset_rows(results_dir, dataset):
    corvae_variant = f"Dlatent_{LATENT_VARIANT_SUFFIX[dataset]}"
    coreset_variant = f"Doriginal_{CORESET_VARIANT_SUFFIX[dataset]}"
    corvae = read_variant_metrics(results_dir, dataset, corvae_variant)
    mlp_vae = read_variant_metrics(results_dir, dataset, "MLP_Dlatent")
    coreset = read_variant_metrics(results_dir, dataset, coreset_variant)
    parts = [
        extract_method_rows(corvae, "CorVAE-Latent", "latent", SELECTOR_METHODS, dataset),
        extract_method_rows(corvae, "CorVAE-Reconstructed", "original", SELECTOR_METHODS, dataset),
        extract_method_rows(mlp_vae, "MLP-VAE-Latent", "latent", SELECTOR_METHODS, dataset),
        extract_method_rows(mlp_vae, "MLP-VAE-Reconstructed", "original", SELECTOR_METHODS, dataset),
        extract_method_rows(coreset, "Coreset Only", "original", SELECTOR_METHODS, dataset),
    ]
    return pd.concat(parts, ignore_index=True)


def collect_all_rows(results_dir):
    return pd.concat(
        [collect_dataset_rows(results_dir, dataset) for dataset in DATASETS],
        ignore_index=True,
    )


def holm_adjust(p_values):
    p_values = np.asarray(p_values, dtype=float)
    order = np.argsort(p_values)
    family_size = len(p_values)
    scaled = (family_size - np.arange(family_size)) * p_values[order]
    adjusted_sorted = np.minimum(np.maximum.accumulate(scaled), 1.0)
    adjusted = np.empty(family_size)
    adjusted[order] = adjusted_sorted
    return adjusted


def nemenyi_critical_difference(method_count, block_count):
    return NEMENYI_Q_ALPHA_K5 * np.sqrt(
        method_count * (method_count + 1) / (6.0 * block_count)
    )


def ablation_cell_statistics(rows, dataset, model, ipc):
    selected = rows[
        (rows["dataset"] == dataset)
        & (rows["model"] == model)
        & (rows["IPC"] == ipc)
        & (rows["selector"] == "k-means")
    ]
    corvae = selected.loc[selected["method_name"] == "CorVAE-Latent", "balanced_accuracy"]
    mlp_vae = selected.loc[selected["method_name"] == "MLP-VAE-Latent", "balanced_accuracy"]
    return corvae, mlp_vae


def welch_from_summary(corvae_values, mlp_values):
    mean_corvae, mean_mlp = corvae_values.mean(), mlp_values.mean()
    std_corvae = max(corvae_values.std(ddof=1), 1e-9)
    std_mlp = max(mlp_values.std(ddof=1), 1e-9)
    _, p_value = stats.ttest_ind_from_stats(
        mean_corvae, std_corvae, len(corvae_values),
        mean_mlp, std_mlp, len(mlp_values),
        equal_var=False,
    )
    return mean_corvae - mean_mlp, p_value


def compute_ablation_table(rows):
    records = []
    for ipc in ABLATION_IPC_VALUES:
        for dataset in DATASETS:
            for model in ABLATION_MODEL_ORDER:
                if (dataset, model) in MISSING_COMBINATIONS:
                    continue
                corvae, mlp_vae = ablation_cell_statistics(rows, dataset, model, ipc)
                delta, p_raw = welch_from_summary(corvae, mlp_vae)
                records.append(
                    {"dataset": dataset, "model": model, "ipc": ipc, "delta": delta, "p_raw": p_raw}
                )
    table = pd.DataFrame(records)
    table["p_holm"] = holm_adjust(table["p_raw"])
    table["significant_raw"] = table["p_raw"] < ALPHA
    table["significant_holm"] = table["p_holm"] < ALPHA
    return table


def build_heatmap_frames(ablation_table, ipc):
    index = [ABLATION_MODEL_LABELS[model] for model in ABLATION_MODEL_ORDER]
    columns = [ABLATION_DATASET_LABELS[dataset] for dataset in DATASETS]
    values = pd.DataFrame(np.nan, index=index, columns=columns)
    annotations = pd.DataFrame("", index=index, columns=columns)
    cell_types = pd.DataFrame("missing", index=index, columns=columns)
    for dataset, model in MISSING_COMBINATIONS:
        row, column = ABLATION_MODEL_LABELS[model], ABLATION_DATASET_LABELS[dataset]
        annotations.loc[row, column] = "N/A"
        cell_types.loc[row, column] = "not_available"
    for cell in ablation_table[ablation_table["ipc"] == ipc].itertuples():
        row = ABLATION_MODEL_LABELS[cell.model]
        column = ABLATION_DATASET_LABELS[cell.dataset]
        if cell.significant_holm:
            values.loc[row, column] = cell.delta
            annotations.loc[row, column] = f"{round(cell.delta, 3) + 0.0:+.3f}*"
            cell_types.loc[row, column] = "significant"
        else:
            annotations.loc[row, column] = f"{round(cell.delta, 3) + 0.0:+.3f}"
            cell_types.loc[row, column] = "non_significant"
    return values, annotations, cell_types


def draw_heatmap_cell_texts(axis, values, annotations, cell_types):
    for y, row in enumerate(values.index):
        for x, column in enumerate(values.columns):
            cell_type = cell_types.loc[row, column]
            text = annotations.loc[row, column]
            if cell_type == "significant":
                text_color = "white" if abs(values.loc[row, column]) > 0.14 else "#1A1A1A"
                axis.text(x + 0.5, y + 0.5, text, ha="center", va="center", fontsize=12, color=text_color)
            elif cell_type == "non_significant":
                axis.text(x + 0.5, y + 0.5, text, ha="center", va="center", fontsize=12, color="#666666")
            elif cell_type == "not_available":
                axis.add_patch(
                    Rectangle((x, y), 1, 1, facecolor=NOT_AVAILABLE_COLOR, edgecolor="white", lw=1.5)
                )
                axis.text(x + 0.5, y + 0.5, text, ha="center", va="center", fontsize=12, color="white")


def draw_heatmap_panel(axis, ablation_table, ipc, show_colorbar, colormap):
    values, annotations, cell_types = build_heatmap_frames(ablation_table, ipc)
    sns.heatmap(
        np.zeros(values.shape), ax=axis, cmap=mcolors.ListedColormap(["#EDEDED"]),
        cbar=False, annot=False, linewidths=1.5, linecolor="white",
    )
    sns.heatmap(
        values, ax=axis, cmap=colormap, center=0, vmin=-0.30, vmax=0.30,
        mask=(cell_types != "significant"), annot=False, cbar=show_colorbar,
        linewidths=1.5, linecolor="white",
        cbar_kws={"label": "Δ Balanced Accuracy\n(CorVAE − MLP-VAE)"} if show_colorbar else None,
    )
    draw_heatmap_cell_texts(axis, values, annotations, cell_types)
    axis.set_title(f"IPC = {ipc}", fontsize=15, pad=12)
    axis.set_xlabel("Dataset", fontsize=14)
    axis.tick_params(axis="y", rotation=0, labelsize=12)
    axis.tick_params(axis="x", labelsize=12)
    axis.set_xticklabels(axis.get_xticklabels(), rotation=0)


def format_colorbar(figure):
    colorbar_axis = figure.axes[-1]
    colorbar_axis.tick_params(labelsize=12)
    colorbar_axis.yaxis.label.set_size(14)


def plot_ablation_heatmap(ablation_table, output_path):
    sns.set_theme(style="white", font_scale=1.1)
    figure, axes = plt.subplots(
        1, len(ABLATION_IPC_VALUES), figsize=(5.5 * len(ABLATION_IPC_VALUES), 6), sharey=True
    )
    colormap = sns.diverging_palette(10, 250, s=85, l=45, as_cmap=True)
    for index, ipc in enumerate(ABLATION_IPC_VALUES):
        is_last = index == len(ABLATION_IPC_VALUES) - 1
        draw_heatmap_panel(axes[index], ablation_table, ipc, is_last, colormap)
    axes[0].set_ylabel("Classifier", fontsize=14)
    format_colorbar(figure)
    figure.suptitle("CorVAE vs. MLP-VAE Baseline", fontsize=18)
    plt.tight_layout()
    figure.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def average_selectors_per_seed(rows):
    keys = ["dataset", "method_name", "model", "IPC", "seed"]
    return rows.groupby(keys, as_index=False)["balanced_accuracy"].mean()


def pair_method_means(per_seed_rows, ipc_values):
    in_grouping = per_seed_rows[per_seed_rows["IPC"].isin(ipc_values)]
    keys = ["dataset", "model", "method_name"]
    means = in_grouping.groupby(keys)["balanced_accuracy"].mean().unstack("method_name")
    return means.reindex(columns=METHOD_ORDER)


def friedman_ranks(block_means):
    ranks = block_means.apply(
        lambda block: pd.Series(stats.rankdata(-block.to_numpy()), index=block.index), axis=1
    )
    return ranks


def friedman_for_grouping(complete_blocks):
    statistic, p_value = stats.friedmanchisquare(
        *[complete_blocks[method].to_numpy() for method in METHOD_ORDER]
    )
    average_ranks = friedman_ranks(complete_blocks).mean()
    critical_difference = nemenyi_critical_difference(len(METHOD_ORDER), len(complete_blocks))
    return statistic, p_value, average_ranks, critical_difference


def select_complete_pairs(pair_means):
    complete = pair_means.dropna()
    return complete, len(pair_means) - len(complete)


def compute_friedman_table(per_seed_rows):
    records = []
    ranks_by_grouping = {}
    for grouping, ipc_values in IPC_GROUPINGS.items():
        complete, dropped = select_complete_pairs(pair_method_means(per_seed_rows, ipc_values))
        statistic, p_value, average_ranks, critical_difference = friedman_for_grouping(complete)
        ranks_by_grouping[grouping] = (average_ranks, critical_difference)
        record = {
            "grouping": grouping,
            "N": len(complete),
            "dropped_pairs": dropped,
            "chi2": statistic,
            "p": p_value,
            "CD": critical_difference,
        }
        record.update({f"rank_{method}": average_ranks[method] for method in METHOD_ORDER})
        records.append(record)
    return pd.DataFrame(records), ranks_by_grouping


def find_cliques(sorted_ranks, critical_difference):
    values = sorted_ranks.to_numpy()
    cliques = []
    for start in range(len(values)):
        end = start
        while end + 1 < len(values) and values[end + 1] - values[start] < critical_difference:
            end += 1
        if end > start and not any(start >= s and end <= e for s, e in cliques):
            cliques.append((start, end))
    return cliques


def draw_rank_axis(axis, method_count, critical_difference):
    axis.plot([1, method_count], [0, 0], color="black", lw=1.5)
    for tick in range(1, method_count + 1):
        axis.plot([tick, tick], [0, 0.12], color="black", lw=1.5)
        axis.text(tick, 0.2, str(tick), ha="center", va="bottom", fontsize=12)
    axis.plot([1, 1 + critical_difference], [0.85, 0.85], color="black", lw=2)
    for end in (1, 1 + critical_difference):
        axis.plot([end, end], [0.78, 0.92], color="black", lw=2)
    axis.text(1 + critical_difference / 2, 0.95, f"CD = {critical_difference:.2f}",
              ha="center", va="bottom", fontsize=12)


def draw_method_labels(axis, sorted_ranks, label_top, label_step):
    method_count = len(sorted_ranks)
    left_count = method_count // 2
    for position, (method, rank) in enumerate(sorted_ranks.items()):
        is_left = position < left_count
        level = position if is_left else method_count - 1 - position
        y = -(label_top + level * label_step)
        edge_x = 0.85 if is_left else method_count + 0.15
        axis.plot([rank, rank, edge_x], [0, y, y], color="black", lw=1)
        axis.text(
            edge_x + (-0.08 if is_left else 0.08), y,
            f"{METHOD_DISPLAY_NAMES[method]} ({rank:.2f})",
            ha="right" if is_left else "left", va="center", fontsize=12,
        )


def draw_clique_bars(axis, sorted_ranks, critical_difference, bar_top, bar_step):
    values = sorted_ranks.to_numpy()
    for level, (start, end) in enumerate(find_cliques(sorted_ranks, critical_difference)):
        y = -(bar_top + level * bar_step)
        axis.plot([values[start] - 0.04, values[end] + 0.04], [y, y], color="black", lw=4,
                  solid_capstyle="round")


def draw_critical_difference_panel(axis, grouping, average_ranks, critical_difference):
    sorted_ranks = average_ranks.sort_values()
    bar_count = len(find_cliques(sorted_ranks, critical_difference))
    bar_top, bar_step = 0.3, 0.3
    label_top = bar_top + bar_count * bar_step + 0.35
    label_step = 0.5
    draw_rank_axis(axis, len(sorted_ranks), critical_difference)
    draw_clique_bars(axis, sorted_ranks, critical_difference, bar_top, bar_step)
    draw_method_labels(axis, sorted_ranks, label_top, label_step)
    axis.set_xlim(-2.6, 9.6)
    axis.set_ylim(-(label_top + 2 * label_step + 0.3), 1.5)
    axis.set_title(grouping, fontsize=14, loc="left")
    axis.axis("off")


def plot_critical_difference_diagram(ranks_by_grouping, output_path):
    figure, axes = plt.subplots(len(ranks_by_grouping), 1, figsize=(12, 4.2 * len(ranks_by_grouping)))
    for axis, (grouping, (average_ranks, critical_difference)) in zip(axes, ranks_by_grouping.items()):
        draw_critical_difference_panel(axis, grouping, average_ranks, critical_difference)
    plt.tight_layout()
    figure.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def per_pair_seed_values(per_seed_rows):
    keys = ["dataset", "model", "IPC", "method_name"]
    return {
        key: group.sort_values("seed")["balanced_accuracy"].to_numpy()
        for key, group in per_seed_rows.groupby(keys)
    }


def welch_outcome(first_values, second_values):
    _, p_value = stats.ttest_ind(first_values, second_values, equal_var=False)
    if np.isnan(p_value) or p_value >= ALPHA:
        return "tie"
    return "win" if first_values.mean() > second_values.mean() else "loss"


def pairwise_statistics_for_ipc(seed_values, pairs, first_method, second_method, ipc):
    deltas, outcomes = [], []
    for dataset, model in pairs:
        first = seed_values[(dataset, model, ipc, first_method)]
        second = seed_values[(dataset, model, ipc, second_method)]
        deltas.append(first.mean() - second.mean())
        outcomes.append(welch_outcome(first, second))
    return np.array(deltas), outcomes


def pairwise_record(first_method, second_method, ipc, deltas, outcomes):
    _, p_raw = stats.wilcoxon(deltas)
    return {
        "comparison": f"{first_method} vs {second_method}",
        "ipc": ipc,
        "n_pairs": len(deltas),
        "wins": outcomes.count("win"),
        "ties": outcomes.count("tie"),
        "losses": outcomes.count("loss"),
        "mean_delta": deltas.mean(),
        "p_raw": p_raw,
    }


def evaluated_pairs(per_seed_rows):
    pairs = per_seed_rows[["dataset", "model"]].drop_duplicates()
    return sorted(set(pairs.itertuples(index=False, name=None)) - MISSING_COMBINATIONS)


def compute_pairwise_table(per_seed_rows):
    seed_values = per_pair_seed_values(per_seed_rows)
    pairs = evaluated_pairs(per_seed_rows)
    comparison_tables = []
    for first_method, second_method in PAIRWISE_COMPARISONS:
        records = []
        for ipc in IPC_VALUES:
            deltas, outcomes = pairwise_statistics_for_ipc(
                seed_values, pairs, first_method, second_method, ipc
            )
            records.append(pairwise_record(first_method, second_method, ipc, deltas, outcomes))
        table = pd.DataFrame(records)
        table["p_holm"] = holm_adjust(table["p_raw"])
        comparison_tables.append(table)
    return pd.concat(comparison_tables, ignore_index=True)


def summarize(ablation_table, friedman_table, pairwise_table):
    lost = ablation_table[ablation_table["significant_raw"] & ~ablation_table["significant_holm"]]
    print(
        f"Ablation: {int(ablation_table['significant_raw'].sum())} cells significant before Holm, "
        f"{int(ablation_table['significant_holm'].sum())} after Holm ({len(lost)} lost)."
    )
    for row in friedman_table.itertuples():
        print(f"Friedman {row.grouping}: N={row.N}, chi2={row.chi2:.2f}, p={row.p:.3g}, CD={row.CD:.3f}.")
    significant = int((pairwise_table["p_holm"] < ALPHA).sum())
    print(f"Pairwise Wilcoxon: {significant} of {len(pairwise_table)} tests significant after Holm.")


def parse_arguments():
    parser = argparse.ArgumentParser(description="Statistical analysis of CorVAE results.")
    parser.add_argument("--results_dir", default="results/checkpoint")
    parser.add_argument("--output_dir", default="results/statistics")
    return parser.parse_args()


def main():
    arguments = parse_arguments()
    output_dir = Path(arguments.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = collect_all_rows(arguments.results_dir)

    ablation_table = compute_ablation_table(rows)
    ablation_table.to_csv(output_dir / "ablation_welch_holm.csv", index=False)
    plot_ablation_heatmap(ablation_table, output_dir / "ablation_heatmap_holm.png")

    per_seed_rows = average_selectors_per_seed(rows)
    friedman_table, ranks_by_grouping = compute_friedman_table(per_seed_rows)
    friedman_table.to_csv(output_dir / "friedman_nemenyi.csv", index=False)
    plot_critical_difference_diagram(ranks_by_grouping, output_dir / "cd_diagram.png")

    pairwise_table = compute_pairwise_table(per_seed_rows)
    pairwise_table.to_csv(output_dir / "pairwise_wilcoxon_holm.csv", index=False)

    summarize(ablation_table, friedman_table, pairwise_table)


if __name__ == "__main__":
    main()
