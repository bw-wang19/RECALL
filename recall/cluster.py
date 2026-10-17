"""Cluster layer representations and select samples nearest each centroid."""

import argparse
import re

import numpy as np
import torch
from sklearn.cluster import KMeans, MiniBatchKMeans
from sklearn.metrics import (
    adjusted_rand_score,
    completeness_score,
    fowlkes_mallows_score,
    homogeneity_score,
    v_measure_score,
)
from sklearn.metrics.cluster import contingency_matrix

from .config import load_config, project_path


class Cluster:
    def __init__(self, cluster_alg="kmeans", **kwargs):
        self.cluster_alg = cluster_alg
        self.cluster_models = {"kmeans": KMeans, "mini-batch-kmeans": MiniBatchKMeans}
        self.args = {
            "n_clusters": kwargs.get("n_clusters", kwargs.get("n_cluster", 20)),
            "max_iter": kwargs.get("max_iter", 300),
            "random_state": kwargs.get("random_state", 42),
            "n_init": kwargs.get("n_init", 10),
        }
        if cluster_alg == "mini-batch-kmeans":
            self.args["batch_size"] = kwargs.get("batch_size", 1024)
        self.data = []
        self.layer_ids = []
        self.results = {}

    def load_feature(self, feature_save_pth):
        feature_dir = project_path(feature_save_pth)
        stats = torch.load(
            feature_dir / "statistics_target.pkl", map_location="cpu", weights_only=False
        )
        saved_layers = [
            int(re.fullmatch(r"layer_(\d+)_output\.pt", path.name)[1])
            for path in feature_dir.glob("layer_*_output.pt")
        ]
        self.layer_ids = sorted(stats.get("layer_ids", saved_layers))
        self.data = [
            torch.load(
                feature_dir / f"layer_{layer}_output.pt", map_location="cpu", weights_only=False
            ).float()
            for layer in self.layer_ids
        ]
        subjects = stats["subjects"]
        label_ids = {label: idx for idx, label in enumerate(dict.fromkeys(subjects))}
        self.results.update(
            layer_ids=self.layer_ids,
            true_labels=subjects,
            true_labels_ids=[label_ids[label] for label in subjects],
        )

    def fit(self):
        self.results.update(
            predict_labels=[], centroids=[], cluster_alg=self.cluster_alg, args=self.args.copy()
        )
        for layer_id, data in zip(self.layer_ids, self.data):
            model = self.cluster_models[self.cluster_alg](**self.args).fit(data.numpy())
            self.results["predict_labels"].append(model.labels_)
            self.results["centroids"].append(model.cluster_centers_)
            print(f"Layer {layer_id}: clustering complete", flush=True)

    def nearest_centroid(self, k_nearest=1, save_path=None, random_select=False):
        nearest_by_layer = []
        rng = np.random.default_rng(self.args["random_state"])
        for data, labels, centroids in zip(
            self.data, self.results["predict_labels"], self.results["centroids"]
        ):
            distances = np.linalg.norm(data.numpy() - centroids[labels], axis=1)
            nearest = []
            for cluster_id in range(len(centroids)):
                members = np.flatnonzero(labels == cluster_id)
                if random_select:
                    selected = rng.choice(members, size=min(k_nearest, len(members)), replace=False)
                else:
                    selected = members[np.argsort(distances[members])[:k_nearest]]
                nearest.append(selected.tolist())
            nearest_by_layer.append(nearest)
        self.results["nearest_indices"] = nearest_by_layer
        if save_path is not None:
            output_dir = project_path(save_path) / "clusters"
            output_dir.mkdir(parents=True, exist_ok=True)
            output_file = output_dir / f"nearest_indices_{self.cluster_alg}.pkl"
            torch.save(nearest_by_layer, output_file)
            print(f"Nearest samples saved to {output_file}", flush=True)
        return nearest_by_layer

    def performance_statics(self):
        labels_true = self.results["true_labels_ids"]
        metrics = {name: [] for name in ("ari", "homogeneity", "completeness", "v_measure", "fmi", "purity")}
        score_functions = {
            "ari": adjusted_rand_score,
            "homogeneity": homogeneity_score,
            "completeness": completeness_score,
            "v_measure": v_measure_score,
            "fmi": fowlkes_mallows_score,
        }
        for labels in self.results["predict_labels"]:
            for name, score in score_functions.items():
                metrics[name].append(score(labels_true, labels))
            counts = contingency_matrix(labels_true, labels)
            metrics["purity"].append(counts.max(axis=0).sum() / len(labels_true))
        self.results["metrics"] = metrics
        return metrics

    def plot_metrics(self, save_path):
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots()
        for name, values in self.results["metrics"].items():
            ax.plot(self.layer_ids, values, label=name)
        ax.set(xlabel="Layer", ylabel="Score")
        ax.legend()
        output_dir = project_path(save_path) / "figures" / self.cluster_alg
        output_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_dir / f"metrics_{self.cluster_alg}.png", bbox_inches="tight")
        plt.close(fig)


def run(config):
    args = {"centroids": True, "k_nearest": 1, "random_select": False, "plot": False, **config}
    cluster = Cluster(**args)
    cluster.load_feature(args["feature_save_pth"])
    cluster.fit()
    if args["centroids"]:
        cluster.nearest_centroid(
            k_nearest=args["k_nearest"],
            save_path=args["feature_save_pth"],
            random_select=args["random_select"],
        )
    if args["plot"]:
        cluster.performance_statics()
        cluster.plot_metrics(args["feature_save_pth"])
    return cluster


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", "--config_pth", default="configs/cluster.yaml")
    args = parser.parse_args()
    run(load_config(args.config))


if __name__ == "__main__":
    main()
