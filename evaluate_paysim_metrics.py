import argparse
import json
import os
import pickle
import time
from contextlib import contextmanager
from datetime import datetime
from typing import NamedTuple, Optional

import numpy as np
import fastcluster
import pandas as pd
import torch
from scipy.cluster.hierarchy import fcluster
from sklearn.neighbors import NearestCentroid
from tqdm import tqdm
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from distill import distill_with_kmeans
from main import flatten_vectors
from models_vae import EncoderModel, MLP_EncoderModel
from utils import (
    MODELS,
    load_reconstructed_data,
    preprocessing,
    read_json_config,
)

METRIC_NAMES = [
    "balanced_accuracy",
    "precision",
    "recall",
    "f1",
    "pr_auc",
    "roc_auc",
]
RUN_KEY_COLUMNS = ["method", "space", "selector", "model", "seed"]
GROUP_COLUMNS = ["method", "space", "selector", "model"]
PER_RUN_FILE = "per_run_metrics.csv"
PROGRESS_FILE = "progress.log"
AGGREGATED_FILE = "aggregated_metrics.csv"
VALIDATION_FILE = "validation_balanced_accuracy.csv"
PARALLEL_MODELS = {"rf"}
ENCODING_BATCH_SIZE = 1024
MAX_CLUSTERING_SAMPLES = 100000
PREPROCESSING_SEED = 0
FULL_DATA_METHOD = "Full-data"
ALL_METHODS = ["CorVAE", "MLP-VAE", "Coreset Only", "Full"]
ALL_SELECTORS = ["k-means", "ag"]


class Experiment(NamedTuple):
    method: str
    space: str
    selector: str
    checkpoint: str
    architecture: Optional[str] = None
    hyperparameters_path: Optional[str] = None


class Evaluation(NamedTuple):
    X_train: np.ndarray
    y_train: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray


def parse_args():
    parser = argparse.ArgumentParser(
        description="Minority-class metrics for the PaySim results"
    )
    parser.add_argument("--metadata_path", default="data/paysim/metadata.json")
    parser.add_argument("--checkpoint_root", default="results/checkpoint")
    parser.add_argument("--output_dir", default="results/paysim_minority_metrics")
    parser.add_argument(
        "--corvae_hyperparameters", default="tune_vae/best_hyperparams.json"
    )
    parser.add_argument(
        "--mlp_vae_hyperparameters",
        default="tune_vae/tune_mlp_paysim/best_hyperparams_mlp.json",
    )
    parser.add_argument("--ipc", type=int, default=10)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(5, 10)))
    parser.add_argument("--full_seed", type=int, default=0)
    parser.add_argument(
        "--models",
        nargs="+",
        default=["logreg", "mlp", "naive_bayes", "rf", "xgb"],
        choices=list(MODELS),
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        default=ALL_METHODS,
        choices=ALL_METHODS,
    )
    parser.add_argument(
        "--selectors", nargs="+", default=ALL_SELECTORS, choices=ALL_SELECTORS
    )
    return parser.parse_args()


def build_all_experiments(args):
    corvae = os.path.join(args.checkpoint_root, "checkpoint_paysim_Dlatent_I")
    mlp_vae = os.path.join(args.checkpoint_root, "checkpoint_paysim_MLP_Dlatent")
    original = os.path.join(args.checkpoint_root, "checkpoint_paysim_Doriginal_I")
    experiments = []
    for method, checkpoint, architecture, hyperparameters in [
        ("CorVAE", corvae, "transformer", args.corvae_hyperparameters),
        ("MLP-VAE", mlp_vae, "mlp", args.mlp_vae_hyperparameters),
    ]:
        for space in ["Latent", "Reconstructed"]:
            for selector in ALL_SELECTORS:
                experiments.append(
                    Experiment(
                        method, space, selector, checkpoint, architecture, hyperparameters
                    )
                )
    for selector in ALL_SELECTORS:
        experiments.append(Experiment("Coreset Only", "Original", selector, original))
    experiments.append(Experiment("Full", "Original", FULL_DATA_METHOD, original))
    return experiments


def select_experiments(experiments, args):
    return [
        experiment
        for experiment in experiments
        if experiment.method in args.methods
        and (experiment.selector in args.selectors or experiment.selector not in ALL_SELECTORS)
    ]


def seeds_for(experiment, args):
    if experiment.method == "Full":
        return [args.full_seed]
    return args.seeds


def stored_space(experiment):
    return "latent" if experiment.space == "Latent" else "original"


def best_params_path(experiment, ipc, seed, model_name):
    ipc_value = 0 if experiment.method == "Full" else ipc
    folder = f"best_models_{experiment.selector}_seed_{seed}_space_{stored_space(experiment)}"
    return os.path.join(
        experiment.checkpoint,
        experiment.selector,
        f"IPC_{ipc_value}",
        folder,
        f"{model_name}_best_params.json",
    )


def load_best_params(experiment, ipc, seed, model_name):
    with open(best_params_path(experiment, ipc, seed, model_name), "r") as file:
        return json.load(file)


class PaysimData:
    def __init__(self, metadata_path):
        self.metadata_path = metadata_path
        self.config = read_json_config(metadata_path)
        self.base_dir = os.path.dirname(metadata_path)
        self.one_hot = self.preprocess("one-hot", concat=True)
        self.ordinal = None

    def load_raw_splits(self):
        names = ["X_train", "y_train", "X_test", "y_test"]
        return [
            np.load(os.path.join(self.base_dir, f"{name}.npy"), allow_pickle=True)
            for name in names
        ]

    def preprocess(self, encoding, concat=False):
        return preprocessing(
            self.config,
            *self.load_raw_splits(),
            encoding=encoding,
            concat=concat,
            random_state=PREPROCESSING_SEED,
        )

    def ordinal_inputs(self):
        if self.ordinal is None:
            self.ordinal = self.preprocess("ordinal")
        return self.ordinal


class ProgressTracker:
    def __init__(self, total_units, log_path):
        self.total_units = total_units
        self.completed_units = 0
        self.start_time = time.time()
        self.log_path = log_path
        self.nested_seconds = []
        self.bar = tqdm(total=total_units, unit="unit")

    @contextmanager
    def unit(self, description):
        begin = time.time()
        self.nested_seconds.append(0.0)
        yield
        total_seconds = time.time() - begin
        elapsed = total_seconds - self.nested_seconds.pop()
        if self.nested_seconds:
            self.nested_seconds[-1] += total_seconds
        self.record(description, elapsed)

    def record(self, description, elapsed):
        self.completed_units += 1
        self.bar.update(1)
        self.bar.set_postfix_str(description)
        seconds_per_unit = (time.time() - self.start_time) / self.completed_units
        eta_minutes = seconds_per_unit * (self.total_units - self.completed_units) / 60
        line = (
            f"{datetime.now():%Y-%m-%d %H:%M:%S} | {description} | {elapsed:.1f}s | "
            f"{self.completed_units}/{self.total_units} | ETA {eta_minutes:.1f} min"
        )
        with open(self.log_path, "a", encoding="utf-8") as file:
            file.write(f"{line}\n")


class LatentEncoder:
    def __init__(self, data, device, tracker):
        self.data = data
        self.device = device
        self.tracker = tracker
        self.cached_key = None
        self.cached_value = None

    def encode(self, experiment, seed):
        key = (experiment.checkpoint, seed)
        if key != self.cached_key:
            self.cached_value = None
            with self.tracker.unit(f"encode {experiment.method} seed {seed}"):
                self.cached_value = self.encode_splits(experiment, seed)
            self.cached_key = key
        return self.cached_value

    def encode_splits(self, experiment, seed):
        encoder = load_encoder(experiment, seed, self.device)
        X_num_train, X_cat_train, X_num_test, X_cat_test, y_train, y_test = (
            self.data.ordinal_inputs()[:6]
        )
        train_z = encode_in_batches(encoder, X_num_train, X_cat_train, self.device)
        test_z = encode_in_batches(encoder, X_num_test, X_cat_test, self.device)
        return train_z, y_train, test_z, y_test


def load_vae_hyperparameters(path):
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)["best_params"]


def load_encoder(experiment, seed, device):
    vae_dir = os.path.join(experiment.checkpoint, "vae")
    hyperparameters = load_vae_hyperparameters(experiment.hyperparameters_path)
    with open(os.path.join(vae_dir, f"pre_encoders_seed_{seed}.pkl"), "rb") as file:
        pre_encoders = pickle.load(file)
    num_cols, categories = pre_encoders["num_cols"], pre_encoders["categories"]
    if experiment.architecture == "mlp":
        encoder = MLP_EncoderModel(
            d_numerical=num_cols,
            categories=categories,
            d_token=hyperparameters.get("d_token", 4),
            n_hidden_layers=hyperparameters.get("n_hidden_layers", 2),
            hidden_dim=hyperparameters.get("hidden_dim", 128),
            mlp_dropout=hyperparameters.get("mlp_dropout", 0.3),
        )
    else:
        encoder = EncoderModel(
            hyperparameters.get("num_layers", 2),
            num_cols,
            categories,
            hyperparameters.get("d_token", 4),
            n_head=hyperparameters.get("n_head", 1),
            factor=hyperparameters.get("factor", 32),
        )
    weights = torch.load(
        os.path.join(vae_dir, f"encoder_seed_{seed}.pt"), map_location=device
    )
    encoder.load_state_dict(weights)
    return encoder.to(device).eval()


def encode_in_batches(encoder, X_num, X_cat, device):
    batches = []
    with torch.no_grad():
        for start in range(0, len(X_num), ENCODING_BATCH_SIZE):
            stop = start + ENCODING_BATCH_SIZE
            numeric = torch.tensor(X_num[start:stop], dtype=torch.float32).to(device)
            categorical = torch.tensor(X_cat[start:stop], dtype=torch.long).to(device)
            batches.append(encoder(numeric, categorical).detach().cpu().numpy())
    return np.concatenate(batches, axis=0)


def select_coreset(selector, features, labels, ipc, seed):
    if selector == "k-means":
        return distill_with_kmeans(
            features, labels, num_centroids=ipc, get_closest=False, seed=seed
        )
    return agglomerative_coreset(features, labels, ipc, seed)


def subsample_for_clustering(class_features, seed):
    if len(class_features) <= MAX_CLUSTERING_SAMPLES:
        return class_features
    rng = np.random.RandomState(seed)
    chosen = rng.choice(len(class_features), MAX_CLUSTERING_SAMPLES, replace=False)
    return class_features[chosen]


def agglomerative_coreset(features, labels, ipc, seed):
    centroids = []
    centroid_labels = []
    for class_id in np.unique(labels):
        fitted = subsample_for_clustering(features[labels == class_id], seed)
        tree = fastcluster.linkage_vector(fitted, method="ward")
        assignments = fcluster(tree, t=ipc, criterion="maxclust")
        centroids.append(NearestCentroid().fit(fitted, assignments).centroids_)
        centroid_labels.extend([class_id] * ipc)
    return np.vstack(centroids), np.array(centroid_labels)


def latent_evaluation(experiment, ipc, seed, latent_encoder):
    train_z, y_train, test_z, y_test = latent_encoder.encode(experiment, seed)
    coreset_z, coreset_y = select_coreset(
        experiment.selector, flatten_vectors(train_z), y_train, ipc, seed
    )
    return Evaluation(coreset_z, coreset_y, flatten_vectors(test_z), y_test)


def reconstructed_evaluation(experiment, ipc, seed, data):
    X_train, X_test, y_train, y_test, num_scaler, cat_encoder, label_encoder = data.one_hot
    csv_path = os.path.join(
        experiment.checkpoint,
        "vae",
        "reconstructed_data",
        f"IPC_{ipc}",
        f"method_{experiment.selector}_seed_{seed}.csv",
    )
    reconstructed = pd.read_csv(csv_path)
    coreset_X, coreset_y = load_reconstructed_data(
        reconstructed, data.metadata_path, num_scaler, cat_encoder, label_encoder
    )
    return Evaluation(coreset_X, coreset_y, X_test, y_test)


def original_evaluation(experiment, ipc, seed, data):
    X_train, X_test, y_train, y_test = data.one_hot[:4]
    if experiment.method == "Full":
        return Evaluation(X_train, y_train, X_test, y_test)
    coreset_X, coreset_y = select_coreset(
        experiment.selector, X_train, y_train, ipc, seed
    )
    return Evaluation(coreset_X, coreset_y, X_test, y_test)


def build_evaluation(experiment, ipc, seed, data, latent_encoder):
    if experiment.space == "Latent":
        return latent_evaluation(experiment, ipc, seed, latent_encoder)
    if experiment.space == "Reconstructed":
        return reconstructed_evaluation(experiment, ipc, seed, data)
    return original_evaluation(experiment, ipc, seed, data)


def fit_classifier(experiment, model_name, params, evaluation):
    configuration = MODELS[model_name]
    arguments = {**configuration["static_args"], **params}
    if experiment.method == "Full" and model_name in PARALLEL_MODELS:
        arguments["n_jobs"] = -1
    classifier = configuration["constructor"](**arguments)
    return classifier.fit(evaluation.X_train, evaluation.y_train)


def minority_metrics(classifier, X_test, y_test):
    y_pred = classifier.predict(X_test)
    positive_column = int(np.where(classifier.classes_ == 1)[0][0])
    positive_scores = classifier.predict_proba(X_test)[:, positive_column]
    return {
        "balanced_accuracy": balanced_accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, pos_label=1, zero_division=0),
        "recall": recall_score(y_test, y_pred, pos_label=1, zero_division=0),
        "f1": f1_score(y_test, y_pred, pos_label=1, zero_division=0),
        "pr_auc": average_precision_score(y_test, positive_scores),
        "roc_auc": roc_auc_score(y_test, positive_scores),
    }


def read_per_run(path):
    if os.path.exists(path):
        return pd.read_csv(path)
    return pd.DataFrame(columns=RUN_KEY_COLUMNS + METRIC_NAMES)


def completed_runs(per_run_path):
    per_run = read_per_run(per_run_path)
    return set(map(tuple, per_run[RUN_KEY_COLUMNS].to_numpy().tolist()))


def append_row(path, row):
    pd.DataFrame([row]).to_csv(path, mode="a", header=not os.path.exists(path), index=False)


def run_key(experiment, model_name, seed):
    return (experiment.method, experiment.space, experiment.selector, model_name, seed)


def pending_models(experiment, seed, args, done):
    return [name for name in args.models if run_key(experiment, name, seed) not in done]


def count_units(experiments, args, done):
    units = 0
    encodings = set()
    for experiment in experiments:
        for seed in seeds_for(experiment, args):
            pending = pending_models(experiment, seed, args, done)
            if pending:
                units += 1 + len(pending)
                if experiment.space == "Latent":
                    encodings.add((experiment.checkpoint, seed))
    return units + len(encodings)


def evaluate_experiment(experiment, seed, args, data, latent_encoder, tracker, per_run_path):
    pending = pending_models(experiment, seed, args, completed_runs(per_run_path))
    if not pending:
        return
    label = f"{experiment.method}|{experiment.space}|{experiment.selector}|seed {seed}"
    with tracker.unit(f"coreset {label}"):
        evaluation = build_evaluation(experiment, args.ipc, seed, data, latent_encoder)
    for model_name in pending:
        with tracker.unit(f"fit {label}|{model_name}"):
            params = load_best_params(experiment, args.ipc, seed, model_name)
            classifier = fit_classifier(experiment, model_name, params, evaluation)
            metrics = minority_metrics(classifier, evaluation.X_test, evaluation.y_test)
            row = dict(zip(RUN_KEY_COLUMNS, run_key(experiment, model_name, seed)))
            append_row(per_run_path, {**row, **metrics})


def aggregate_metrics(per_run):
    grouped = per_run.groupby(GROUP_COLUMNS, sort=False)[METRIC_NAMES]
    means = grouped.mean().add_suffix("_mean")
    stds = grouped.std(ddof=1).add_suffix("_std")
    counts = grouped.size().rename("n_seeds")
    aggregated = pd.concat([means, stds], axis=1)
    ordered = [f"{name}_{stat}" for name in METRIC_NAMES for stat in ("mean", "std")]
    return pd.concat([aggregated[ordered], counts], axis=1).round(3).reset_index()


def stored_balanced_accuracy(stored, experiment, ipc, model_name, seed):
    rows = stored[
        (stored["method"] == experiment.selector)
        & (stored["space"] == stored_space(experiment))
        & (stored["model"] == model_name)
    ]
    if experiment.method != "Full":
        rows = rows[(rows["IPC"] == ipc) & (rows["seed"] == seed)]
    return rows["test_balanced"].iloc[-1] if len(rows) else np.nan


def build_validation(per_run, experiments, ipc):
    lookup = {(e.method, e.space, e.selector): e for e in experiments}
    stored_cache = {}
    records = []
    for _, run in per_run.iterrows():
        experiment = lookup[(run["method"], run["space"], run["selector"])]
        if experiment.checkpoint not in stored_cache:
            stored_cache[experiment.checkpoint] = pd.read_csv(
                os.path.join(experiment.checkpoint, "metrics.csv")
            )
        stored = stored_balanced_accuracy(
            stored_cache[experiment.checkpoint],
            experiment,
            ipc,
            run["model"],
            run["seed"],
        )
        records.append(
            {
                **{column: run[column] for column in RUN_KEY_COLUMNS},
                "recomputed_balanced_accuracy": round(run["balanced_accuracy"], 3),
                "stored_test_balanced": stored,
                "absolute_difference": abs(round(run["balanced_accuracy"], 3) - stored),
            }
        )
    return pd.DataFrame(records)


def write_summaries(args, experiments, per_run_path):
    per_run = read_per_run(per_run_path)
    aggregate_metrics(per_run).to_csv(
        os.path.join(args.output_dir, AGGREGATED_FILE), index=False
    )
    build_validation(per_run, experiments, args.ipc).to_csv(
        os.path.join(args.output_dir, VALIDATION_FILE), index=False
    )


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    per_run_path = os.path.join(args.output_dir, PER_RUN_FILE)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    all_experiments = build_all_experiments(args)
    experiments = select_experiments(all_experiments, args)
    data = PaysimData(args.metadata_path)
    done = completed_runs(per_run_path)
    tracker = ProgressTracker(
        count_units(experiments, args, done),
        os.path.join(args.output_dir, PROGRESS_FILE),
    )
    latent_encoder = LatentEncoder(data, device, tracker)
    seeds = sorted({seed for e in experiments for seed in seeds_for(e, args)})
    for seed in seeds:
        for experiment in experiments:
            if seed in seeds_for(experiment, args):
                evaluate_experiment(
                    experiment, seed, args, data, latent_encoder, tracker, per_run_path
                )
    write_summaries(args, all_experiments, per_run_path)


if __name__ == "__main__":
    main()
