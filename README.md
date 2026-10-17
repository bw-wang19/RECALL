# RECALL

**REpresentation-aligned Catastrophic-forgetting ALLeviation via Hierarchical Model Merging**

Implementation of the EMNLP 2025 paper [RECALL: REpresentation-aligned Catastrophic-forgetting ALLeviation via Hierarchical Model Merging](https://aclanthology.org/2025.emnlp-main.829/).

RECALL merges task-specific language models using similarities between their hidden representations. It selects representative examples from the **current task**, compares candidate models layer by layer, and uses those similarities to weight parameter fusion. Historical task data is not required.

## Installation

Use Python 3.10–3.12. The core dependencies are PyTorch 2.6, Transformers 4.49 and Datasets 3.3.

```bash
git clone https://github.com/bw-wang19/RECALL.git
cd RECALL
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

For CPU-only use, install PyTorch from its CPU index before the remaining requirements:

```bash
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

Optional clustering plots require `pip install matplotlib`.

## Small end-to-end example

```bash
python scripts/smoke_test.py
```

This downloads a tiny random Llama checkpoint, creates two small candidate models and seven example instructions, and runs all seven stages on the CPU. It checks sample counts, normalized weights, the merged parameters, and model reload and generation. Generated files are placed in `outputs/smoke/`.

This example checks the implementation; a random model does not provide meaningful task accuracy.

## Prepare task data

```bash
python -m recall.prepare_data \
  --datasets sst2 squad20 medmcqa iwslt2017-en-fr race \
  --output-dir data
```

The task prompts follow the original preprocessing code. Each labeled split is saved both as a Hugging Face dataset directory, such as `data/medmcqa/train/`, and as Alpaca JSONL, such as `data/medmcqa/train.jsonl`. The command also creates `data/dataset_info.json` for LLaMA-Factory. Add `--max-samples 100` for a small subset per split.

| Task | Dataset | Evaluation split in the supplied registry |
| --- | --- | --- |
| Sentiment classification | SST-2 | validation |
| Question answering | SQuAD 2.0 | validation |
| Medical multiple choice | MedMCQA | validation |
| English-to-French translation | IWSLT2017 | test |
| Reading comprehension | RACE | test |

SST-2 and MedMCQA public test labels are unavailable, so preprocessing keeps their train and validation splits. IWSLT2017 uses the official converted Parquet revision. Configure prepared dataset directories in `configs/datasets.yaml`.

## Prepare model checkpoints

Candidates must be **full checkpoints** with the same Llama/Qwen2 architecture, parameter layout, tokenizer, and source initialization. Export LoRA adapters into full checkpoints before merging.

The optional training configuration uses Qwen2-7B-Instruct and LLaMA-Factory:

```bash
pip install -r requirements-training.txt
llamafactory-cli train configs/training/lora_sft.yaml
llamafactory-cli export configs/training/export_lora.yaml
```

The supplied example trains SST-2. Change `dataset`, `max_samples`, and `output_dir` in the training YAML and the corresponding adapter/export paths in the export YAML for each expert. Hyperparameters are examples to adapt to your hardware and task. Multi-GPU training can use `FORCE_TORCHRUN=1` and the supplied DeepSpeed configuration.

Register checkpoints in `configs/models.yaml`. Local paths are relative to the repository root; Hugging Face repository IDs use `huggingface_id`:

```yaml
qwen2-7b-instruct:
  huggingface_id: Qwen/Qwen2-7B-Instruct
qwen2-7b-medmcqa:
  local_path: checkpoints/qwen2-7b/medmcqa
```

The default configuration expects five locally prepared task experts. Their weights are not included. To use Llama-2 or a different task sequence, update the registry and candidate list. Including the pretrained base checkpoint among candidates is optional.

## Run RECALL

Set these fields in `configs/main.yaml`:

- `dataset`: the current task used to select representative samples.
- `main_model`: the reference model, normally the model fine-tuned on that task.
- `merge_models`: the ordered list of candidate models to merge.
- `n_clusters`: clusters per hidden layer; the paper uses 20.
- `similarity_method`: `rbf` by default, with length scale 1.0.

The supplied configuration uses MedMCQA as the current task and its expert as the reference model.

```bash
CUDA_VISIBLE_DEVICES=0 python -m recall.main --config configs/main.yaml
```

`configs/feature.yaml` controls batch size, token pooling, input fields, maximum token length, and device. The defaults use mean pooling over instruction and output text, truncate to 512 tokens, and select CUDA when available. Padding tokens are excluded from pooling. Set `device: cpu` for a CPU run or adjust `max_length` for your data.

For multiple GPUs, set `nproc_per_node: 2` in the main configuration and run:

```bash
CUDA_VISIBLE_DEVICES=0,1 python -m recall.main --config configs/main.yaml
```

Feature extraction distributes examples across processes without duplicating samples. Each process holds one full model. Merging runs on the CPU, accumulates in float32, and keeps the merged model plus one candidate in host memory, with additional memory needed while loading checkpoints. Size RAM accordingly for 7B models.

### Pipeline and outputs

| Stage | Operation | Output |
| --- | --- | --- |
| 1 | Extract reference representations on current-task data | `outputs/features/<model>_<dataset>_<pooling>/` |
| 2 | Cluster each layer and select nearest samples | `clusters/nearest_indices_kmeans.pkl` within that directory |
| 3 | Deduplicate selected indices across layers | `outputs/typical/` |
| 4 | Extract reference and candidate representations on selected samples | `outputs/features/typical_features/` |
| 5 | Compute representation similarities | `similarity_matrix.npy` within that directory |
| 6 | Softmax over models independently for each layer | `weights_info.pkl` within that directory |
| 7 | Fuse model parameters | `outputs/models/<count>merge/<reference>_<dataset>_<method>/` |

Set `stage_sequence` to a subset, for example `[5, 6, 7]`, to reuse existing features. Keep the model order and data configuration consistent when resuming. Source YAML files are not rewritten by the pipeline; multi-process extraction writes its runtime configurations under the output directory.

Individual components also have command-line entry points:

```bash
python -m recall.feature --config configs/feature.yaml
python -m recall.cluster --config configs/cluster.yaml
python -m recall.merge --config configs/merge.yaml
```

For the full merger, extract all hidden layers (`target_layer: all`). Hidden state 0 is the embedding output. Transformer blocks use their corresponding representation-derived weights; embeddings use the first block's weights, while final normalization and the LM head use uniform weights, following the original implementation. Tied embeddings and output heads are separated when merging to preserve these distinct weights.

Other similarity choices are `cosine`, `linear_cka`, `kernel_cka`, `euclidean`, and `mmd`. Distances are negated before softmax so closer representations receive greater weight. The default RBF follows the paper's main method.

## Repository layout

```text
recall/                 Core pipeline, feature extraction, clustering and merging
configs/                Model/data registries and stage configurations
configs/training/       Optional LoRA training, export and DeepSpeed examples
scripts/smoke_test.py    Tiny-model end-to-end example
requirements.txt        Core dependencies
requirements-training.txt  Optional LLaMA-Factory dependencies
```

The repository contains source code, configuration, and documentation. Data, checkpoints, features, logs, and experiment outputs are generated locally and ignored by Git. Paper experiments used LLaMA-Factory for training and OpenCompass/vLLM for evaluation; the old environment-specific OpenCompass configurations are not part of this release, and the small example does not reproduce the paper's benchmark scores.

## Citation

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

[Apache License 2.0](LICENSE).
