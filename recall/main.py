"""Run the seven stages of RECALL from a YAML configuration."""

import argparse
import subprocess
import sys

from datasets import load_from_disk
import numpy as np
import torch
import yaml

from .config import ROOT, dataset_path, load_config, project_path
from .similarity import merging_weights, representation_similarity


def feature_config(config, model, typical=False):
    feature = load_config(config["feature_config_pth"])
    feature.update(
        model=model,
        dataset="typical" if typical else config["dataset"],
        feature_save_pth=str(project_path(config["feature_pth"]) / "typical_features") if typical else config["feature_pth"],
        models_info=config["models_info"],
        datasets_info=config["datasets_info"],
    )
    if typical:
        feature["dataset_path"] = str(project_path(config["typical_dataset_pth"]))
    return feature


def extract_features(config, model, typical=False):
    feature = feature_config(config, model, typical)
    nproc = config.get("nproc_per_node", 1)
    if nproc == 1:
        from .feature import run
        run(feature)
    else:
        runtime_dir = project_path(config["feature_pth"]) / "runtime_configs"
        runtime_dir.mkdir(parents=True, exist_ok=True)
        runtime_path = runtime_dir / f"{model}_{feature['dataset']}.yaml"
        with runtime_path.open("w", encoding="utf-8") as stream:
            yaml.safe_dump(feature, stream)
        subprocess.run(
            [sys.executable, "-m", "torch.distributed.run", "--standalone",
             f"--nproc_per_node={nproc}", "-m", "recall.feature", "--config", str(runtime_path)],
            cwd=ROOT,
            check=True,
        )


def feature_directory(config, model, typical=False):
    pooling = load_config(config["feature_config_pth"])["pooling_type"]
    parent = project_path(config["feature_pth"])
    if typical:
        parent /= "typical_features"
    dataset = "typical" if typical else config["dataset"]
    return parent / f"{model}_{dataset}_{pooling}"


def stage_1(config):
    """Extract the reference model's representations on the current task."""
    extract_features(config, config["main_model"])


def stage_2(config):
    """Cluster each hidden layer and find samples nearest to its centroids."""
    from .cluster import run
    cluster = load_config(config["cluster_config_pth"])
    cluster.update(
        feature_save_pth=str(feature_directory(config, config["main_model"])),
        centroids=True,
        random_select=config.get("random_select", False),
        n_clusters=config["n_clusters"],
    )
    run(cluster)


def stage_3(config):
    """Union representative sample indices across clusters and layers."""
    source = dataset_path(config["dataset"], config["datasets_info"], load_config(config["feature_config_pth"])["split"])
    samples = load_from_disk(str(source))
    cluster_alg = load_config(config["cluster_config_pth"]).get("cluster_alg", "kmeans")
    indices_path = feature_directory(config, config["main_model"]) / f"clusters/nearest_indices_{cluster_alg}.pkl"
    per_layer = torch.load(indices_path, map_location="cpu", weights_only=False)
    indices = sorted({int(index) for layer in per_layer for cluster in layer for index in cluster})
    target = project_path(config["typical_dataset_pth"])
    samples.select(indices).save_to_disk(str(target))
    print(f"Selected {len(indices)} representative samples from {len(samples)}", flush=True)


def stage_4(config):
    """Extract aligned representations for the reference and candidate models."""
    for model in dict.fromkeys([config["main_model"], *config["merge_models"]]):
        extract_features(config, model, typical=True)


def stage_5(config):
    """Compare reference and candidate representations at each hidden layer."""
    reference_dir = feature_directory(config, config["main_model"], typical=True)
    layer_ids = torch.load(reference_dir / "statistics_target.pkl", map_location="cpu", weights_only=False)["layer_ids"]
    layer_files = [reference_dir / f"layer_{layer}_output.pt" for layer in sorted(layer_ids)]
    similarities = np.empty((len(config["merge_models"]), len(layer_files)), dtype=np.float32)
    for layer_index, reference_file in enumerate(layer_files):
        reference = torch.load(reference_file, map_location="cpu", weights_only=True)
        for model_index, model in enumerate(config["merge_models"]):
            candidate_file = feature_directory(config, model, typical=True) / reference_file.name
            candidate = torch.load(candidate_file, map_location="cpu", weights_only=True)
            similarities[model_index, layer_index] = representation_similarity(
                reference, candidate, config["similarity_method"], config.get("rbf_length_scale", 1.0),
            )
    np.save(project_path(config["feature_pth"]) / "typical_features/similarity_matrix.npy", similarities)


def stage_6(config):
    """Softmax over candidate models independently for each transformer block."""
    parent = project_path(config["feature_pth"]) / "typical_features"
    weights = merging_weights(np.load(parent / "similarity_matrix.npy"))
    torch.save(
        {"weights_matrix": weights, "partition_layers": list(range(len(weights) - 1))},
        parent / "weights_info.pkl",
    )


def merged_directory(config):
    return project_path(config["save_pth"]) / f"{len(config['merge_models'])}merge" / f"{config['main_model']}_{config['dataset']}_{config['similarity_method']}"


def stage_7(config):
    """Merge full checkpoints with the computed layer-wise weights."""
    from .merge import run
    run({
        "models": config["merge_models"],
        "models_info": config["models_info"],
        "weights_info": str(project_path(config["feature_pth"]) / "typical_features/weights_info.pkl"),
        "save_pth": str(merged_directory(config)),
    })


def run(config):
    stages = {1: stage_1, 2: stage_2, 3: stage_3, 4: stage_4, 5: stage_5, 6: stage_6, 7: stage_7}
    for stage in config["stage_sequence"]:
        print(f"Stage {stage}: {stages[stage].__doc__}", flush=True)
        stages[stage](config)
    print("RECALL pipeline finished", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", "--main_config_pth", default="configs/main.yaml")
    run(load_config(parser.parse_args().config))


if __name__ == "__main__":
    main()
