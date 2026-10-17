"""Merge full Llama/Qwen2 checkpoints with layer-wise weights on the CPU."""

import argparse
import re

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .config import load_config, model_path, project_path


def parameter_group(name, partition_layers):
    if "embed_tokens" in name:
        return 0
    if name in ("lm_head.weight", "model.norm.weight"):
        return -1
    layer = int(re.search(r"\.layers\.(\d+)\.", name).group(1))
    return int(np.searchsorted(partition_layers, layer))


@torch.no_grad()
def model_merge(models_pth, weights, partition_layers, save_pth):
    """Accumulate one checkpoint at a time in float32, then save a full model."""
    for index, path in enumerate(models_pth):
        print(f"Merging model {index + 1}/{len(models_pth)}: {path}", flush=True)
        model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.float32)
        if index == 0:
            merged_model = model
            # Different embedding/head weights require independent parameters.
            if merged_model.config.tie_word_embeddings:
                merged_model.lm_head.weight = torch.nn.Parameter(merged_model.lm_head.weight.clone())
                merged_model.config.tie_word_embeddings = False
            merged_state = merged_model.state_dict()
            for name, parameter in merged_state.items():
                parameter.mul_(float(weights[parameter_group(name, partition_layers), index]))
        else:
            for name, parameter in model.state_dict().items():
                merged_state[name].add_(parameter, alpha=float(weights[parameter_group(name, partition_layers), index]))
        del model

    save_pth = project_path(save_pth)
    merged_model.save_pretrained(save_pth)
    tokenizer = AutoTokenizer.from_pretrained(models_pth[0])
    tokenizer.save_pretrained(save_pth)
    print(f"Merged checkpoint saved to {save_pth}", flush=True)
    return merged_model, tokenizer


def run(config):
    weights_info = torch.load(project_path(config["weights_info"]), map_location="cpu", weights_only=False)
    return model_merge(
        [model_path(name, config["models_info"]) for name in config["models"]],
        weights_info["weights_matrix"],
        weights_info["partition_layers"],
        config["save_pth"],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", "--merge_config_pth", default="configs/merge.yaml")
    run(load_config(parser.parse_args().config))


if __name__ == "__main__":
    main()
