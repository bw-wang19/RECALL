"""Extract pooled hidden states in dataset order, on one device or with torchrun."""

import argparse
import os
from contextlib import nullcontext

import torch
import torch.distributed as dist
from datasets import DatasetDict, load_from_disk
from torch.utils.data import DataLoader, Dataset, Subset
from transformers import AutoModel, AutoTokenizer

from .config import dataset_path, load_config, model_path, project_path


def feature_pooling(feature, pooling_type="mean", attention_mask=None):
    """Pool token representations without including padding tokens."""
    if attention_mask is None:
        attention_mask = torch.ones(feature.shape[:2], device=feature.device)
    mask = attention_mask.bool()
    expanded_mask = mask.unsqueeze(-1)
    if pooling_type == "mean":
        return (feature * expanded_mask).sum(dim=1) / expanded_mask.sum(dim=1)
    if pooling_type == "max":
        return feature.masked_fill(~expanded_mask, -torch.inf).max(dim=1).values
    if pooling_type == "min":
        return feature.masked_fill(~expanded_mask, torch.inf).min(dim=1).values
    if pooling_type == "last":
        positions = torch.arange(feature.shape[1], device=feature.device)
        last_positions = (positions * mask).max(dim=1).values
        return feature[torch.arange(feature.shape[0], device=feature.device), last_positions]
    raise ValueError(f"Unknown pooling type: {pooling_type}")


class CentralDataset(Dataset):
    """Read the instruction, output, or both from an Alpaca-style dataset."""

    def __init__(self, samples, sample_type="all"):
        self.samples = samples
        self.sample_type = sample_type

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        if self.sample_type == "all":
            text = f"Instruction:{sample['instruction']}\nOutput:{sample['output']}"
        elif self.sample_type in {"instruction", "output"}:
            text = sample[self.sample_type]
        else:
            raise ValueError(f"Unknown sample type: {self.sample_type}")
        return {"idx": idx, "text": text}


def run(config):
    """Save one feature tensor per layer; return its directory on rank zero."""
    args = {
        "models_info": "configs/models.yaml",
        "datasets_info": "configs/datasets.yaml",
        "split": "train",
        "target_layer": "all",
        "sample_type": "all",
        "pooling_type": "mean",
        "batch_size": 8,
        "max_length": 512,
        "use_amp": True,
        "device": "auto",
        **config,
    }
    rank = int(os.environ.get("RANK", 0))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    requested_device = args["device"]
    if requested_device == "auto":
        requested_device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(requested_device)
    if device.type == "cuda":
        if world_size > 1 or device.index is None:
            device = torch.device("cuda", local_rank)
        torch.cuda.set_device(device)

    # Only pooled CPU tensors are communicated, so batches may differ across ranks.
    owns_process_group = world_size > 1 and not dist.is_initialized()
    if owns_process_group:
        dist.init_process_group(backend="gloo")
    try:
        source = model_path(args["model"], args["models_info"])
        model = AutoModel.from_pretrained(
            source,
            torch_dtype=torch.float16 if device.type == "cuda" else torch.float32,
            trust_remote_code=True,
        ).to(device).eval()
        tokenizer = AutoTokenizer.from_pretrained(source, trust_remote_code=True)
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token

        source_dataset = (
            project_path(args["dataset_path"])
            if args.get("dataset_path")
            else dataset_path(args["dataset"], args["datasets_info"], split=args["split"])
        )
        samples = load_from_disk(str(source_dataset))
        if isinstance(samples, DatasetDict):
            samples = samples[args["split"]]
        dataset = CentralDataset(samples, sample_type=args["sample_type"])
        # DistributedSampler pads to an equal size, which would repeat dataset rows.
        shard = Subset(dataset, range(rank, len(dataset), world_size))
        dataloader = DataLoader(shard, batch_size=args["batch_size"], shuffle=False)

        target_layers = args["target_layer"]
        if target_layers == "all" or target_layers == ["all"]:
            target_layers = list(range(model.config.num_hidden_layers + 1))
        elif isinstance(target_layers, (int, str)):
            target_layers = [int(target_layers)]
        else:
            target_layers = [int(layer) for layer in target_layers]

        local_indices = []
        local_outputs = {layer: [] for layer in target_layers}
        for batch_id, batch in enumerate(dataloader, start=1):
            inputs = tokenizer(
                batch["text"],
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=args["max_length"],
            ).to(device)
            amp_context = (
                torch.autocast(device_type="cuda", dtype=torch.float16)
                if device.type == "cuda" and args["use_amp"]
                else nullcontext()
            )
            with torch.inference_mode(), amp_context:
                output = model(**inputs, output_hidden_states=True, use_cache=False)
                for layer in target_layers:
                    pooled = feature_pooling(
                        output.hidden_states[layer], args["pooling_type"], inputs["attention_mask"]
                    )
                    local_outputs[layer].append(pooled.cpu())
            local_indices.extend(batch["idx"].tolist())
            del output, inputs, pooled
            print(f"Rank {rank}: batch {batch_id}/{len(dataloader)}", flush=True)

        payload = (
            torch.tensor(local_indices, dtype=torch.long),
            {
                layer: torch.cat(outputs) if outputs else None
                for layer, outputs in local_outputs.items()
            },
        )
        local_outputs.clear()
        if world_size > 1:
            gathered = [None] * world_size if rank == 0 else None
            dist.gather_object(payload, gathered, dst=0)
        else:
            gathered = [payload]

        if rank == 0:
            order = torch.cat([indices for indices, _ in gathered]).argsort()
            save_dir = project_path(args["feature_save_pth"]) / (
                f"{args['model']}_{args['dataset']}_{args['pooling_type']}"
            )
            save_dir.mkdir(parents=True, exist_ok=True)
            for layer in target_layers:
                features = torch.cat(
                    [outputs[layer] for _, outputs in gathered if outputs[layer] is not None]
                )[order]
                torch.save(features, save_dir / f"layer_{layer}_output.pt")
            subjects = samples["domain"] if "domain" in samples.column_names else [None] * len(samples)
            torch.save(
                {"subjects": subjects, "layer_ids": target_layers},
                save_dir / "statistics_target.pkl",
            )
            print(f"Features saved to {save_dir}", flush=True)
            return save_dir
    finally:
        if owns_process_group:
            dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", "--config_pth", default="configs/feature.yaml")
    args = parser.parse_args()
    run(load_config(args.config))


if __name__ == "__main__":
    main()
