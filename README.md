<div align="center">

# RECALL

### REpresentation-aligned Catastrophic-forgetting ALLeviation<br>via Hierarchical Model Merging

**EMNLP 2025**

[Bowen Wang](https://github.com/bw-wang19)<sup>*</sup>, Haiyuan Wan<sup>*</sup>, Liwen Shi, Chen Yang, Peng He, Yue Ma, Haochen Han,<br>
Wenhao Li, Tiao Tan, Yongjian Li, Fangming Liu, Yifan Gong, Sheng Zhang

<sup>*</sup>Equal contribution

[![Paper](https://img.shields.io/badge/Paper-ACL_Anthology-b31b1b)](https://aclanthology.org/2025.emnlp-main.829/)
[![PDF](https://img.shields.io/badge/PDF-Read_the_paper-2563eb)](https://aclanthology.org/2025.emnlp-main.829.pdf)
[![License](https://img.shields.io/badge/License-Apache_2.0-green)](LICENSE)

[Overview](#overview) · [Getting Started](#getting-started) · [Usage Guide](docs/usage.md) · [Citation](#citation)

**Official code for our EMNLP 2025 paper.**

</div>

<p align="center">
  <img src="assets/main.svg" alt="RECALL selects typical samples, compares layer-wise model representations, and adaptively merges task knowledge into one model." width="100%">
</p>
<p align="center">
  <em>Overview of RECALL: from representative samples and layer-wise representation similarity to adaptive hierarchical model merging.</em>
</p>

## Overview

We introduce **RECALL**, a representation-aware model merging framework for alleviating catastrophic forgetting in large language models. We use hidden representations as proxies for learned knowledge and adaptively fuse task-specific capabilities into a single model, **without revisiting historical task data**.

RECALL connects representation alignment with parameter fusion in three steps:

1. **Select typical samples.** Cluster the reference model's hidden representations on the current task and select samples nearest to each centroid.
2. **Compare knowledge across models.** Measure layer-wise representation similarity between the newly fine-tuned model and candidate checkpoints on the selected samples.
3. **Merge adaptively by layer.** Turn these similarities into merging weights and fuse model parameters to preserve shared knowledge while incorporating task-specific capabilities.

We study multi-expert merging and sequential continual learning across **SST-2, SQuAD 2.0, MedMCQA, IWSLT2017 English–French, and RACE**, using **Llama-2-7B-chat** and **Qwen2-7B-Instruct**. See our [paper](https://aclanthology.org/2025.emnlp-main.829/) for the experiments and analysis.

## Getting Started

### Installation

Use Python 3.10–3.12.

```bash
git clone https://github.com/bw-wang19/RECALL.git
cd RECALL
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 1. Prepare task data

We provide preprocessing for all five tasks:

```bash
python -m recall.prepare_data \
  --datasets sst2 squad20 medmcqa iwslt2017-en-fr race \
  --output-dir data
```

This writes Hugging Face dataset directories, Alpaca JSONL files, and a LLaMA-Factory dataset registry under `data/`. Dataset paths are configured in [`configs/datasets.yaml`](configs/datasets.yaml).

### 2. Prepare task experts

Register the full task checkpoints in [`configs/models.yaml`](configs/models.yaml). All candidates should share the same architecture, tokenizer, and pretrained initialization. For LoRA experts, export the adapters into full checkpoints first.

```yaml
qwen2-7b-medmcqa:
  local_path: checkpoints/qwen2-7b/medmcqa
```

We provide LLaMA-Factory [training and export configurations](configs/training/) for preparing experts. See the [checkpoint preparation guide](docs/usage.md#prepare-model-checkpoints) for the commands and configuration details.

### 3. Run RECALL

Set the current task, reference model, and candidate checkpoints in [`configs/main.yaml`](configs/main.yaml), then run:

```bash
CUDA_VISIBLE_DEVICES=0 python -m recall.main --config configs/main.yaml
```

| Configuration | Purpose |
| --- | --- |
| `dataset` | Current task used to select typical samples |
| `main_model` | Reference model, normally the expert fine-tuned on the current task |
| `merge_models` | Candidate checkpoints to merge |
| `n_clusters` | Number of clusters per hidden layer; default: `20` |
| `similarity_method` | Representation similarity; default: `rbf` |
| `nproc_per_node` | Number of processes for feature extraction |

The default configuration merges five Qwen2 task experts, with MedMCQA as the current task. Update the checkpoint registry to point to your trained models. Merged checkpoints are saved under `outputs/models/`.

For multi-GPU extraction, resumable stages, individual components, and output details, see the **[usage guide](docs/usage.md)**.

<details>
<summary><strong>Try the complete pipeline with a tiny model</strong></summary>

```bash
python scripts/smoke_test.py
```

This downloads a tiny random Llama model and runs all seven stages on the CPU, including parameter verification, checkpoint reload, and generation. Generated files are saved under `outputs/smoke/`.

</details>

## Citation

If you find our work useful, please cite our paper:

```bibtex
@inproceedings{wang-etal-2025-recall,
  title = "{RECALL}: {RE}presentation-aligned Catastrophic-forgetting {ALL}eviation via Hierarchical Model Merging",
  author = "Wang, Bowen and Wan, Haiyuan and Shi, Liwen and Yang, Chen and He, Peng and Ma, Yue and Han, Haochen and Li, Wenhao and Tan, Tiao and Li, Yongjian and Liu, Fangming and Gong, Yifan and Zhang, Sheng",
  booktitle = "Proceedings of the 2025 Conference on Empirical Methods in Natural Language Processing",
  year = "2025",
  pages = "16381--16395",
  doi = "10.18653/v1/2025.emnlp-main.829",
  url = "https://aclanthology.org/2025.emnlp-main.829/"
}
```

## License

This project is released under the [Apache License 2.0](LICENSE).
