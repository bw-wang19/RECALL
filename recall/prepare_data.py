"""Prepare the five RECALL tasks as Hugging Face datasets and Alpaca JSONL."""

import argparse
import json
from pathlib import Path

from datasets import DatasetDict, load_dataset

from recall.config import project_path


DATASETS = {
    "sst2": ("stanfordnlp/sst2", None),
    "squad20": ("rajpurkar/squad_v2", None),
    "medmcqa": ("openlifescienceai/medmcqa", None),
    "iwslt2017-en-fr": ("IWSLT/iwslt2017", None),
    "race": ("ehovy/race", "all"),
}

TASKS = {
    "sst2": "sentiment classification",
    "squad20": "qa",
    "medmcqa": "single choice",
    "iwslt2017-en-fr": "translation",
    "race": "single choice",
}


def load_task(name: str) -> DatasetDict:
    """Load labeled splits; SST2 and MedMCQA have no public test labels."""
    repo, subset = DATASETS[name]
    if name == "iwslt2017-en-fr":
        # The official main branch uses a legacy loading script. Read its
        # converted Parquet files so datasets >= 4 also works.
        return load_dataset(
            repo,
            data_dir=name,
            revision="refs/convert/parquet",
        )
    if name in {"squad20", "race"}:
        # Read the original files directly: the dataset viewer's newer List
        # metadata is incompatible with the datasets version used for training.
        directory = "squad_v2" if name == "squad20" else "all"
        splits = ("train", "validation") if name == "squad20" else ("train", "validation", "test")
        return load_dataset(
            "parquet",
            data_files={
                split: f"hf://datasets/{repo}@main/{directory}/{split}-*.parquet"
                for split in splits
            },
        )
    dataset = load_dataset(repo, subset)
    if name in {"sst2", "medmcqa"}:
        return DatasetDict({split: dataset[split] for split in ("train", "validation")})
    return dataset


def format_example(example: dict, name: str) -> dict:
    """Apply the prompts and answer labels used in the original experiments."""
    if name == "sst2":
        instruction = (
            f"Statement:\n{example['sentence']}\n"
            "What's sentiment should the above sentence be?\n"
            "OPTIONS:\n- negative.\n- positive.\nAnswer:"
        )
        output = ("negative", "positive")[example["label"]]
    elif name == "squad20":
        instruction = (
            f"{example['context']}\nAccording to the above passage, answer the "
            "following question. If it is impossible to answer according to the "
            "passage, answer `impossible to answer`:\n"
            f"Question:{example['question']}"
        )
        answers = example["answers"]["text"]
        output = answers[0] if answers else "impossible to answer"
    elif name == "medmcqa":
        instruction = (
            f"Question: {example['question']}\nOptions:\n"
            f"A: {example['opa']}\nB: {example['opb']}\n"
            f"C: {example['opc']}\nD: {example['opd']}\n"
            "Choose an correct answer from A/B/C/D.Answer:"
        )
        output = "ABCD"[example["cop"]]
    elif name == "iwslt2017-en-fr":
        translation = example["translation"]
        instruction = (
            "Please translate the following English statements to French:\n"
            f"{translation['en']}"
        )
        output = translation["fr"]
    elif name == "race":
        options = example["options"]
        instruction = (
            "Read the article, and answer the question by replying A, B, C or D.\n\n"
            f"Article:\n{example['article']}\n\nQ:{example['question']}\n\n"
            f"A. {options[0]}\nB. {options[1]}\n"
            f"C. {options[2]}\nD. {options[3]}\n"
        )
        output = example["answer"]
    else:
        raise ValueError(f"Unknown dataset: {name}")
    return {
        "instruction": instruction,
        "output": output,
        "source": "iwslt-en-fr" if name == "iwslt2017-en-fr" else name,
        "domain": name,
        "task": TASKS[name],
    }


def prepare_dataset(
    name: str, output_dir: Path, max_samples: int | None = None, seed: int = 42
) -> dict:
    """Save each labeled split and return its LLaMAFactory registry entries."""
    registry = {}
    for split, dataset in load_task(name).items():
        dataset = dataset.shuffle(seed=seed)
        if max_samples is not None:
            dataset = dataset.select(range(min(max_samples, len(dataset))))
        processed = dataset.map(
            format_example,
            fn_kwargs={"name": name},
            remove_columns=dataset.column_names,
            desc=f"Formatting {name}/{split}",
        )
        directory = output_dir / name
        directory.mkdir(parents=True, exist_ok=True)
        processed.save_to_disk(str(directory / split))
        processed.to_json(str(directory / f"{split}.jsonl"), force_ascii=False)
        key = name if split == "train" else f"{name}_{split}"
        registry[key] = {
            "file_name": f"{name}/{split}.jsonl",
            "formatting": "alpaca",
            "columns": {"prompt": "instruction", "response": "output"},
        }
        print(f"{name}/{split}: {len(processed)} examples -> {directory / split}")
    return registry


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    parser.add_argument("--output-dir", default="data")
    parser.add_argument("--max-samples", type=int, help="Maximum examples per split.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    output_dir = project_path(args.output_dir)
    registry_path = output_dir / "dataset_info.json"
    registry = json.loads(registry_path.read_text(encoding="utf-8")) if registry_path.exists() else {}
    for name in args.datasets:
        registry.update(prepare_dataset(name, output_dir, args.max_samples, args.seed))
    registry_path.write_text(json.dumps(registry, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
