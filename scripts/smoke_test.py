"""Download a tiny Llama and exercise the complete RECALL pipeline on the CPU.

Run from the repository root: python scripts/smoke_test.py
All generated files stay in outputs/smoke/ (ignored by Git).
"""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from datasets import Dataset
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import yaml

from recall.config import ROOT
from recall.main import merged_directory, run
from recall.merge import parameter_group


def write_yaml(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        yaml.safe_dump(content, stream)
    return str(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="hf-internal-testing/tiny-random-LlamaForCausalLM")
    parser.add_argument("--nproc-per-node", type=int, default=1)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    work = ROOT / "outputs/smoke"
    torch.manual_seed(42)
    model = AutoModelForCausalLM.from_pretrained(args.model)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    models = {}
    for name, factor in (("tiny-a", 1.0), ("tiny-b", 1.01)):
        path = work / "checkpoints" / name
        if name == "tiny-b":
            with torch.no_grad():
                for parameter in model.parameters():
                    parameter.mul_(factor)
        model.save_pretrained(path)
        tokenizer.save_pretrained(path)
        models[name] = {"local_path": str(path)}
    del model

    # Odd sample count also exercises uneven distributed shards.
    samples = Dataset.from_dict({
        "instruction": ["Name a color.", "What is two plus two?", "Write a short greeting.",
                        "Translate hello into French.", "Complete: the sky is", "Name a fruit.",
                        "Write one word about science."],
        "output": ["Blue.", "Four.", "Good morning.", "Bonjour.", "blue.", "Apple.", "Physics."],
    })
    data_path = work / "data"
    samples.save_to_disk(str(data_path))
    models_info = write_yaml(work / "models.yaml", models)
    datasets_info = write_yaml(work / "datasets.yaml", {"demo": {"train": str(data_path)}})
    feature_config = write_yaml(work / "feature.yaml", {
        "batch_size": 2, "max_length": 64, "pooling_type": "mean", "sample_type": "all",
        "target_layer": "all", "split": "train", "use_amp": False, "device": args.device,
    })
    cluster_config = write_yaml(work / "cluster.yaml", {
        "cluster_alg": "kmeans", "k_nearest": 1, "random_state": 42, "plot": False,
    })
    config = {
        "stage_sequence": list(range(1, 8)), "dataset": "demo", "main_model": "tiny-a",
        "merge_models": ["tiny-a", "tiny-b"], "models_info": models_info,
        "datasets_info": datasets_info, "feature_config_pth": feature_config,
        "cluster_config_pth": cluster_config, "feature_pth": str(work / "features"),
        "typical_dataset_pth": str(work / "typical"), "save_pth": str(work / "merged"),
        "n_clusters": 2, "random_select": False, "similarity_method": "rbf",
        "nproc_per_node": args.nproc_per_node,
    }
    run(config)

    features = torch.load(work / "features/tiny-a_demo_mean/layer_0_output.pt", weights_only=True)
    assert len(features) == len(samples), "Extracted rows must match input rows exactly"
    weights_info = torch.load(work / "features/typical_features/weights_info.pkl", weights_only=False)
    weights = weights_info["weights_matrix"]
    assert np.isfinite(weights).all()
    np.testing.assert_allclose(weights.sum(axis=1), 1.0, atol=1e-6)
    merged = AutoModelForCausalLM.from_pretrained(merged_directory(config))
    sources = [AutoModelForCausalLM.from_pretrained(models[name]["local_path"]).state_dict() for name in config["merge_models"]]
    for name, parameter in merged.state_dict().items():
        row = parameter_group(name, weights_info["partition_layers"])
        expected = sum(source[name] * float(weights[row, index]) for index, source in enumerate(sources))
        torch.testing.assert_close(parameter, expected, atol=1e-6, rtol=1e-5)
    inputs = tokenizer("Name a color.", return_tensors="pt")
    with torch.no_grad():
        logits = merged(**inputs).logits
        assert torch.isfinite(logits).all()
        generated = merged.generate(**inputs, max_new_tokens=4, do_sample=False, pad_token_id=tokenizer.eos_token_id)
    print(f"Smoke test passed: seven stages, {len(samples)} input rows, exact weighted parameters, model reload and generation.")
    print(f"Generated token IDs: {generated[0].tolist()}")


if __name__ == "__main__":
    main()
