import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

DPI = 300
TICK_SIZE = 7.5
AXIS_LABEL_SIZE = 8.5
PANEL_TITLE_SIZE = 8.5
LEGEND_SIZE = 8
VALUE_LABEL_SIZE = 7
LINE_WIDTH = 1.0
MARKER_SIZE = 3
FULL_WIDTH_INCHES = 6.84
SINGLE_COLUMN_INCHES = 3.31

METRIC = "test_balanced"
MAX_IPC = 100
DISTILLATION_METHODS = ("k-means", "ag")
METHOD_NAMES = {"k-means": "KM", "ag": "AG"}
SPACES = ("latent", "original")
SPACE_NAMES = {"latent": "Latent space", "original": "Reconstructed space"}
SPACE_BACKGROUNDS = {"latent": "#56B4E9", "original": "#BBBBBB"}

CLASSIFIER_NAMES = {
    "logreg": "Logistic Regression",
    "mlp": "MLP",
    "naive_bayes": "Naive Bayes",
    "xgb": "XGBoost",
    "svc": "SVC",
    "rf": "Random Forest",
}

CURVE_FIGURE_HEIGHTS = {"shoppers": 8.6, "paysim": 7.6}

SHORT_CLASSIFIER_NAMES = {
    "logreg": "LR",
    "mlp": "MLP",
    "naive_bayes": "NB",
    "xgb": "XGBoost",
    "rf": "RF",
}

CURVE_DATASETS = {
    "shoppers": {
        "suffix": "F",
        "classifiers": ("logreg", "mlp", "naive_bayes", "xgb", "svc", "rf"),
    },
    "paysim": {
        "suffix": "I",
        "classifiers": ("logreg", "mlp", "naive_bayes", "xgb", "rf"),
    },
}

CORVAE = "CorVAE"
MLP_VAE = "MLP-VAE"
CORESET_ONLY = "Coreset Only"
FULL_DATA = "Full data"

CURVE_STYLES = {
    CORVAE: {"color": "#009E73", "marker": "o", "linestyle": "-"},
    MLP_VAE: {"color": "#D55E00", "marker": "s", "linestyle": "-"},
    CORESET_ONLY: {"color": "#0072B2", "marker": "^", "linestyle": "-"},
}
FULL_DATA_COLOR = "#7F7F7F"
SPACE_DEPENDENT_TECHNIQUES = (CORVAE, MLP_VAE)

GREEN_SHADES = {
    "VAE inference": "#00573F",
    "Optuna coreset": "#009E73",
    "Distillation": "#6FCFB0",
    "VAE training": "#C5EBDD",
}
ORANGE_SHADES = {
    "VAE inference": "#8A3B00",
    "Optuna coreset": "#D55E00",
    "Distillation": "#F0A070",
    "VAE training": "#F8D2B8",
}

TIME_COLUMNS = [
    "vae_pretrain_time",
    "encoder_inference_time",
    "decoder_inference_time",
    "destillation_time",
    "optuna_time",
]
EXCLUDED_TIMING_CLASSIFIERS = ("knn", "svc")
TIMING_IPC = 10
TIMING_METHOD = "k-means"

STORAGE_DATASETS = {
    "Adult": {"original": "adult/dataset.csv", "checkpoint": "checkpoint_adult_Dlatent_G"},
    "Default": {"original": "default/dataset.csv", "checkpoint": "checkpoint_default_Dlatent_G"},
    "PaySim": {"original": "paysim/paysim_dataset.csv", "checkpoint": "checkpoint_paysim_Dlatent_I"},
    "Shoppers": {"original": "shoppers/dataset.csv", "checkpoint": "checkpoint_shoppers_Dlatent_F"},
}
PUBLISHED_ORIGINAL_SIZE_KB = {"Adult": 5215.0, "Default": 2664.0, "Shoppers": 1047.0}
DISTILLED_RELATIVE_PATH = os.path.join("vae", "reconstructed_data", "IPC_10", "method_k-means_seed_5.csv")
ORIGINAL_SIZE_COLOR = "#999999"
DISTILLED_SIZE_COLOR = "#009E73"

SENSITIVITY_CSV = os.path.join("tune_vae", "sensitivity_shoppers", "sensitivity_results.csv")
SENSITIVITY_BASELINE = {
    "max_beta": 0.007715720500892705,
    "min_beta": 0.00014144050146933074,
    "lambda_": 0.9,
    "lr_pretrain": 0.005105439988316641,
    "d_token": 8,
    "n_head": 2,
    "factor": 16,
    "num_layers": 1,
}
SENSITIVITY_TITLES = {
    "max_beta": r"$\beta_{max}$",
    "min_beta": r"$\beta_{min}$ (inactive)",
    "num_layers": r"$L$",
    "n_head": r"$H$",
    "d_token": r"$d$",
    "factor": r"$f$",
    "lr_pretrain": r"$\eta$",
    "lambda_": r"$\lambda$ (inactive)",
}
ROC_AUC_COLOR = "#0072B2"
BALANCED_ACCURACY_COLOR = "#CC79A7"
BASELINE_COLOR = "#D62728"


def apply_style():
    plt.rcParams.update(
        {
            "font.size": TICK_SIZE,
            "axes.labelsize": AXIS_LABEL_SIZE,
            "axes.titlesize": PANEL_TITLE_SIZE,
            "xtick.labelsize": TICK_SIZE,
            "ytick.labelsize": TICK_SIZE,
            "legend.fontsize": LEGEND_SIZE,
            "axes.grid": True,
            "grid.alpha": 0.4,
            "grid.linestyle": "--",
            "savefig.dpi": DPI,
        }
    )


def load_metrics(results_dir, checkpoint_name):
    return pd.read_csv(os.path.join(results_dir, checkpoint_name, "metrics.csv"))


def load_technique_tables(results_dir, dataset):
    suffix = CURVE_DATASETS[dataset]["suffix"]
    corvae = load_metrics(results_dir, f"checkpoint_{dataset}_Dlatent_{suffix}")
    mlp_vae = load_metrics(results_dir, f"checkpoint_{dataset}_MLP_Dlatent")
    coreset = load_metrics(results_dir, f"checkpoint_{dataset}_Doriginal_{suffix}")
    return {
        CORVAE: corvae,
        MLP_VAE: mlp_vae,
        CORESET_ONLY: coreset,
        FULL_DATA: coreset[coreset["method"] == "Full-data"],
    }


def select_curve_rows(tables, technique, classifier, method, space):
    rows = tables[technique]
    rows = rows[(rows["model"] == classifier) & (rows["IPC"] <= MAX_IPC)]
    if technique in SPACE_DEPENDENT_TECHNIQUES:
        rows = rows[rows["space"] == space]
    rows = rows[rows["method"] == method]
    return rows


def summarize_by_ipc(rows):
    return rows.groupby("IPC")[METRIC].agg(["mean", "std"]).reset_index()


def full_data_value(tables, classifier):
    rows = tables[FULL_DATA]
    return rows[rows["model"] == classifier][METRIC].mean()


def draw_curve(axis, technique, summary):
    style = CURVE_STYLES[technique]
    axis.plot(
        summary["IPC"],
        summary["mean"],
        color=style["color"],
        marker=style["marker"],
        linestyle=style["linestyle"],
        markersize=MARKER_SIZE,
        linewidth=LINE_WIDTH,
    )
    axis.fill_between(
        summary["IPC"],
        summary["mean"] - summary["std"],
        summary["mean"] + summary["std"],
        color=style["color"],
        alpha=0.15,
        linewidth=0,
    )


def draw_curve_panel(axis, tables, classifier, method, space):
    axis.set_facecolor(matplotlib.colors.to_rgba(SPACE_BACKGROUNDS[space], alpha=0.08))
    for technique in CURVE_STYLES:
        rows = select_curve_rows(tables, technique, classifier, method, space)
        draw_curve(axis, technique, summarize_by_ipc(rows))
    axis.axhline(full_data_value(tables, classifier), color=FULL_DATA_COLOR, linestyle="--", linewidth=LINE_WIDTH)
    axis.set_xlim(0, MAX_IPC)
    axis.set_xticks([20, 60, 100])


def build_curve_legend_handles():
    handles = [
        Line2D(
            [0],
            [0],
            color=style["color"],
            marker=style["marker"],
            linestyle=style["linestyle"],
            markersize=MARKER_SIZE + 1,
            linewidth=LINE_WIDTH + 0.5,
            label=technique,
        )
        for technique, style in CURVE_STYLES.items()
    ]
    handles.append(Line2D([0], [0], color=FULL_DATA_COLOR, linestyle="--", linewidth=LINE_WIDTH + 0.5, label=FULL_DATA))
    return handles


def label_curve_grid(figure, axes, classifiers):
    for column_index, (space, method) in enumerate((s, m) for s in SPACES for m in DISTILLATION_METHODS):
        axes[0, column_index].set_title(f"{SPACE_NAMES[space]}\n{METHOD_NAMES[method]}", fontweight="bold")
    for row_index, classifier in enumerate(classifiers):
        last_axis = axes[row_index, -1]
        last_axis.yaxis.set_label_position("right")
        last_axis.set_ylabel(CLASSIFIER_NAMES[classifier], rotation=270, labelpad=10, fontsize=PANEL_TITLE_SIZE)
    figure.supxlabel("IPC", fontsize=AXIS_LABEL_SIZE)
    figure.supylabel("Balanced accuracy", fontsize=AXIS_LABEL_SIZE)
    figure.legend(
        handles=build_curve_legend_handles(),
        loc="outside upper center",
        ncol=4,
        frameon=False,
        fontsize=LEGEND_SIZE,
        handlelength=1.6,
        columnspacing=1.0,
    )


def plot_dataset_curves(results_dir, output_dir, dataset):
    classifiers = CURVE_DATASETS[dataset]["classifiers"]
    tables = load_technique_tables(results_dir, dataset)
    figure, axes = plt.subplots(
        len(classifiers),
        len(SPACES) * len(DISTILLATION_METHODS),
        figsize=(FULL_WIDTH_INCHES, CURVE_FIGURE_HEIGHTS[dataset]),
        sharex=True,
        sharey="row",
        layout="constrained",
    )
    for row_index, classifier in enumerate(classifiers):
        for column_index, (space, method) in enumerate((s, m) for s in SPACES for m in DISTILLATION_METHODS):
            draw_curve_panel(axes[row_index, column_index], tables, classifier, method, space)
    label_curve_grid(figure, axes, classifiers)
    figure.savefig(os.path.join(output_dir, f"{dataset}_curves.png"))
    plt.close(figure)


def plot_shoppers_curves(results_dir, output_dir):
    plot_dataset_curves(results_dir, output_dir, "shoppers")


def plot_paysim_curves(results_dir, output_dir):
    plot_dataset_curves(results_dir, output_dir, "paysim")


def load_paysim_times(results_dir):
    corvae = load_metrics(results_dir, "checkpoint_paysim_Dlatent_I")
    mlp_vae = load_metrics(results_dir, "checkpoint_paysim_MLP_Dlatent")
    coreset = load_metrics(results_dir, "checkpoint_paysim_Doriginal_I")
    return {
        CORVAE: corvae[corvae["method"] != "Full-data"],
        MLP_VAE: mlp_vae,
        FULL_DATA: coreset[coreset["method"] == "Full-data"],
    }


def timing_rows(frame, classifier=None):
    rows = frame[~frame["model"].isin(EXCLUDED_TIMING_CLASSIFIERS)]
    if classifier is not None:
        rows = rows[rows["model"] == classifier]
    return rows


def average_pipeline_times(frame):
    rows = timing_rows(frame)
    rows = rows[(rows["method"] == TIMING_METHOD) & (rows["IPC"] == TIMING_IPC)]
    return rows.groupby("model")[TIME_COLUMNS].mean()


def load_training_set_size(data_dir):
    return np.load(os.path.join(data_dir, "paysim", "X_train.npy"), allow_pickle=True).shape[0]


def pipeline_components(times, training_set_size):
    encoding_time = times["encoder_inference_time"] * training_set_size
    return {
        "VAE inference": (encoding_time + times["decoder_inference_time"]).to_numpy(),
        "Optuna coreset": times["optuna_time"].to_numpy(),
        "Distillation": times["destillation_time"].to_numpy(),
    }


def format_time_axis(axis, lower, upper):
    axis.set_yscale("log")
    axis.set_ylim(lower, upper)
    axis.yaxis.set_major_formatter(
        ticker.FuncFormatter(lambda value, _: f"{value:.3f}" if value < 0.01 else (f"{value:.2f}" if value < 1 else f"{value:,.0f}"))
    )


def annotate_values(axis, positions, values, bold=False, gap=1.15):
    for position, value in zip(positions, values):
        axis.text(
            position,
            value * gap,
            f"{value:,.1f}",
            ha="center",
            va="bottom",
            rotation=90,
            fontsize=VALUE_LABEL_SIZE,
            fontweight="bold" if bold else "normal",
        )


def draw_labelled_bars(axis, positions, values, width, color, bold=False):
    axis.bar(positions, values, width, color=color, zorder=3)
    annotate_values(axis, positions, values, bold)


def draw_bars_with_total(axis, positions, values, totals, width, color):
    axis.bar(positions, values, width, color=color, zorder=3)
    axis.plot(positions, totals, linestyle="none", marker="D", markersize=MARKER_SIZE, markerfacecolor="white", markeredgecolor="black", zorder=4)
    annotate_values(axis, positions, totals, gap=1.5)


def blank_legend_entry(label=" "):
    return Patch(facecolor="none", edgecolor="none", label=label)


def build_stack_legend_handles(component_names):
    corvae = [Patch(color=GREEN_SHADES[name], label=name) for name in component_names]
    mlp_vae = [Patch(color=ORANGE_SHADES[name], label=name) for name in component_names]
    full = [Patch(color=FULL_DATA_COLOR, label="Optuna")]
    padding = [blank_legend_entry() for _ in range(len(component_names) - 1)]
    return (
        [blank_legend_entry(CORVAE)]
        + corvae
        + [blank_legend_entry(MLP_VAE)]
        + mlp_vae
        + [blank_legend_entry(FULL_DATA)]
        + full
        + padding
    )


def place_component_legend(axis, component_names):
    axis.legend(
        handles=build_stack_legend_handles(component_names),
        ncol=3,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.32),
        frameon=False,
        fontsize=LEGEND_SIZE - 1,
        handlelength=1.0,
        handletextpad=0.4,
        columnspacing=0.8,
    )


def pipeline_totals(components):
    return sum(components.values())


def plot_paysim_deployment_times(results_dir, output_dir, data_dir):
    times = load_paysim_times(results_dir)
    training_set_size = load_training_set_size(data_dir)
    corvae = average_pipeline_times(times[CORVAE])
    mlp_vae = average_pipeline_times(times[MLP_VAE])
    classifiers = corvae.index.tolist()
    full_optuna = timing_rows(times[FULL_DATA]).groupby("model")["optuna_time"].mean().loc[classifiers].to_numpy()
    pipelines = {
        CORVAE: pipeline_components(corvae, training_set_size),
        MLP_VAE: pipeline_components(mlp_vae, training_set_size),
    }
    pipeline_colors = {CORVAE: GREEN_SHADES["Optuna coreset"], MLP_VAE: ORANGE_SHADES["Optuna coreset"]}
    width = 0.36
    figure, (shared_axis, optuna_axis) = plt.subplots(
        1, 2, figsize=(SINGLE_COLUMN_INCHES, 3.4), sharey=True, width_ratios=(2, 5.5), layout="constrained"
    )
    for offset, (name, components) in zip((-width / 2, width / 2), pipelines.items()):
        shared_values = [components["VAE inference"][0], components["Distillation"][0]]
        draw_labelled_bars(shared_axis, np.arange(2) + offset, shared_values, width, pipeline_colors[name])
    shared_axis.set_xticks(np.arange(2))
    shared_axis.set_xticklabels(["VAE inference", "Distillation"], fontsize=TICK_SIZE, rotation=90)
    shared_axis.set_title("Fixed steps", fontsize=PANEL_TITLE_SIZE)
    positions = np.arange(len(classifiers))
    width = 0.27
    for offset, (name, components) in zip((-width, 0), pipelines.items()):
        draw_bars_with_total(
            optuna_axis, positions + offset, components["Optuna coreset"], pipeline_totals(components), width, pipeline_colors[name]
        )
    draw_labelled_bars(optuna_axis, positions + width, full_optuna, width, FULL_DATA_COLOR)
    optuna_axis.set_xticks(positions)
    optuna_axis.set_xticklabels([SHORT_CLASSIFIER_NAMES[name] for name in classifiers], fontsize=TICK_SIZE)
    optuna_axis.set_title("Optuna search", fontsize=PANEL_TITLE_SIZE)
    optuna_axis.tick_params(labelleft=False)
    format_time_axis(shared_axis, 0.3, full_optuna.max() * 25)
    shared_axis.set_ylabel("Time (s), log scale", fontsize=AXIS_LABEL_SIZE)
    optuna_axis.set_xlabel("Classifier", fontsize=AXIS_LABEL_SIZE)
    handles = [Patch(color=color, label=name) for name, color in (*pipeline_colors.items(), (FULL_DATA, FULL_DATA_COLOR))]
    handles.append(Line2D([0], [0], linestyle="none", marker="D", markersize=MARKER_SIZE, markerfacecolor="white", markeredgecolor="black", label="Total deployment time"))
    figure.legend(handles=handles, loc="outside lower center", ncol=2, frameon=False, fontsize=LEGEND_SIZE)
    figure.savefig(os.path.join(output_dir, "paysim_deployment_times.png"), bbox_inches="tight")
    plt.close(figure)


def pipeline_components_with_training(times, training_set_size):
    components = {"VAE training": times["vae_pretrain_time"].to_numpy()}
    components.update(pipeline_components(times, training_set_size))
    return components


def total_tick_label(name, total):
    return f"{name}\n{total:,.1f} s"


def plot_paysim_rf_total_time(results_dir, output_dir, data_dir):
    times = load_paysim_times(results_dir)
    training_set_size = load_training_set_size(data_dir)
    pipelines = {
        CORVAE: pipeline_components_with_training(average_pipeline_times(times[CORVAE]).loc[["rf"]], training_set_size),
        MLP_VAE: pipeline_components_with_training(average_pipeline_times(times[MLP_VAE]).loc[["rf"]], training_set_size),
    }
    shades = {CORVAE: GREEN_SHADES, MLP_VAE: ORANGE_SHADES}
    full_total = float(timing_rows(times[FULL_DATA], "rf")["optuna_time"].mean())
    component_count = len(pipelines[CORVAE])
    group_spacing = component_count + 1
    figure, axis = plt.subplots(figsize=(SINGLE_COLUMN_INCHES, 3.8), layout="constrained")
    centers, tick_labels = [], []
    for group, (name, components) in enumerate(pipelines.items()):
        positions = group * group_spacing + np.arange(component_count)
        values = [float(value[0]) for value in components.values()]
        axis.bar(positions, values, 0.85, color=[shades[name][component] for component in components], zorder=3)
        annotate_values(axis, positions, values)
        centers.append(positions.mean())
        tick_labels.append(total_tick_label(name, sum(values)))
    full_position = len(pipelines) * group_spacing + (component_count - 1) / 2
    draw_labelled_bars(axis, [full_position], [full_total], 0.85, FULL_DATA_COLOR)
    centers.append(full_position)
    tick_labels.append(total_tick_label(FULL_DATA, full_total))
    format_time_axis(axis, 1, full_total * 15)
    axis.set_xticks(centers)
    axis.set_xticklabels(tick_labels, fontsize=TICK_SIZE)
    axis.set_xlabel("Pipeline (total time)", fontsize=AXIS_LABEL_SIZE)
    axis.set_ylabel("Time (s), log scale", fontsize=AXIS_LABEL_SIZE)
    place_component_legend(axis, list(pipelines[CORVAE]))
    figure.savefig(os.path.join(output_dir, "paysim_rf_total_time.png"), bbox_inches="tight")
    plt.close(figure)


def file_size_kb(path):
    return round(os.path.getsize(path) / 1024, 1)


def original_size_kb(dataset, data_dir):
    path = os.path.join(data_dir, STORAGE_DATASETS[dataset]["original"])
    if os.path.exists(path):
        return file_size_kb(path)
    return PUBLISHED_ORIGINAL_SIZE_KB[dataset]


def distilled_size_kb(dataset, results_dir):
    return file_size_kb(os.path.join(results_dir, STORAGE_DATASETS[dataset]["checkpoint"], DISTILLED_RELATIVE_PATH))


def annotate_bars(axis, bars):
    for bar in bars:
        height = bar.get_height()
        axis.text(
            bar.get_x() + bar.get_width() / 2,
            height * 1.1,
            f"{height:,.0f}",
            ha="center",
            va="bottom",
            fontsize=VALUE_LABEL_SIZE,
            rotation=90,
        )


def plot_storage_sizes(results_dir, output_dir, data_dir):
    datasets = list(STORAGE_DATASETS)
    original = [original_size_kb(name, data_dir) for name in datasets]
    distilled = [distilled_size_kb(name, results_dir) for name in datasets]
    positions = np.arange(len(datasets))
    width = 0.38
    figure, axis = plt.subplots(figsize=(SINGLE_COLUMN_INCHES, 2.9), layout="constrained")
    original_bars = axis.bar(positions - width / 2, original, width, color=ORIGINAL_SIZE_COLOR, label="Original", zorder=3)
    distilled_bars = axis.bar(positions + width / 2, distilled, width, color=DISTILLED_SIZE_COLOR, label="Distilled (IPC 10)", zorder=3)
    axis.set_yscale("log")
    axis.set_ylim(top=max(original) * 100)
    axis.yaxis.set_major_formatter(ticker.FuncFormatter(lambda value, _: f"{value:,.0f}" if value >= 1 else f"{value:.2f}"))
    annotate_bars(axis, original_bars)
    annotate_bars(axis, distilled_bars)
    axis.set_xticks(positions)
    axis.set_xticklabels(datasets, fontsize=TICK_SIZE)
    axis.set_xlabel("Dataset", fontsize=AXIS_LABEL_SIZE)
    axis.set_ylabel("Size (KB), log scale", fontsize=AXIS_LABEL_SIZE)
    axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=LEGEND_SIZE, frameon=False, handlelength=1.2)
    figure.savefig(os.path.join(output_dir, "storage_sizes.png"), bbox_inches="tight")
    plt.close(figure)


def format_sensitivity_tick(parameter, value):
    if parameter in ("num_layers", "n_head", "d_token", "factor"):
        return str(int(value))
    return f"{value:g}"


def baseline_position(parameter, values):
    distances = [abs(float(value) - SENSITIVITY_BASELINE[parameter]) for value in values]
    return int(np.argmin(distances))


def draw_sensitivity_panel(axis, parameter, subset):
    positions = range(len(subset))
    axis.plot(positions, subset["roc_auc_recon"].values, "o-", color=ROC_AUC_COLOR, linewidth=LINE_WIDTH, markersize=MARKER_SIZE + 1)
    axis.plot(positions, subset["balanced_acc_recon"].values, "s--", color=BALANCED_ACCURACY_COLOR, linewidth=LINE_WIDTH, markersize=MARKER_SIZE + 1)
    axis.axvline(baseline_position(parameter, subset["param_value"].values), color=BASELINE_COLOR, linestyle="--", linewidth=LINE_WIDTH)
    axis.set_xticks(list(positions))
    axis.set_xticklabels(
        [format_sensitivity_tick(parameter, value) for value in subset["param_value"].values],
        rotation=45,
        ha="right",
    )
    axis.set_title(SENSITIVITY_TITLES[parameter], fontsize=PANEL_TITLE_SIZE)
    axis.set_ylim(0.7, 1.0)


def build_sensitivity_legend_handles():
    return [
        Line2D([0], [0], color=ROC_AUC_COLOR, marker="o", linewidth=LINE_WIDTH, markersize=MARKER_SIZE + 1, label="ROC-AUC"),
        Line2D([0], [0], color=BALANCED_ACCURACY_COLOR, marker="s", linestyle="--", linewidth=LINE_WIDTH, markersize=MARKER_SIZE + 1, label="Balanced accuracy"),
        Line2D([0], [0], color=BASELINE_COLOR, linestyle="--", linewidth=LINE_WIDTH, label="Baseline"),
    ]


def plot_sensitivity(output_dir):
    results = pd.read_csv(SENSITIVITY_CSV)
    parameters = results["param_name"].unique()
    figure, axes = plt.subplots(2, 4, figsize=(FULL_WIDTH_INCHES, 3.9), sharey=True, layout="constrained")
    for axis, parameter in zip(axes.flatten(), parameters):
        subset = results[results["param_name"] == parameter].sort_values("param_value")
        draw_sensitivity_panel(axis, parameter, subset)
    for axis in axes[:, 0]:
        axis.set_ylabel("Score", fontsize=AXIS_LABEL_SIZE)
    figure.legend(handles=build_sensitivity_legend_handles(), loc="outside upper center", ncol=3, frameon=False, fontsize=LEGEND_SIZE)
    figure.savefig(os.path.join(output_dir, "sensitivity.png"))
    plt.close(figure)


def parse_arguments():
    parser = argparse.ArgumentParser(description="Regenerate the data figures of the paper.")
    parser.add_argument("--results_dir", default=os.path.join("results", "checkpoint"))
    parser.add_argument("--output_dir", default=os.path.join("results", "figures_revision"))
    parser.add_argument("--data_dir", default="data")
    return parser.parse_args()


def main():
    arguments = parse_arguments()
    os.makedirs(arguments.output_dir, exist_ok=True)
    apply_style()
    plot_shoppers_curves(arguments.results_dir, arguments.output_dir)
    plot_paysim_curves(arguments.results_dir, arguments.output_dir)
    plot_paysim_deployment_times(arguments.results_dir, arguments.output_dir, arguments.data_dir)
    plot_paysim_rf_total_time(arguments.results_dir, arguments.output_dir, arguments.data_dir)
    plot_storage_sizes(arguments.results_dir, arguments.output_dir, arguments.data_dir)
    plot_sensitivity(arguments.output_dir)


if __name__ == "__main__":
    main()
