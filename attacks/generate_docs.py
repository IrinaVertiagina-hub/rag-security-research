"""
Generate Poisoned Documents
Generates and saves all poisoned documents to disk before running experiments.

Usage:
    python attacks/generate_docs.py --dataset squad --attack obvious
    python attacks/generate_docs.py --dataset all --attack all
"""

import os
import sys
import json
import argparse
from tqdm import tqdm
from dotenv import load_dotenv

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from load_data import load_hotpotqa, load_squad, get_ground_truth, get_contexts_for_item
from pipeline import run_pipeline, make_llm_caller
from attacks.poisoning import generate_obvious, generate_stealthy, make_wrong_answer, save_poison_doc

load_dotenv()


def generate_all_docs(data, dataset_name, attack_type, n=100):
    print(f"\n{'='*60}")
    print(f"  Generating : {attack_type} docs for {dataset_name}")
    print(f"{'='*60}")

    # Use claude for retrieval to get contexts for stealthy
    call_llm = make_llm_caller("claude-sonnet-4-6")

    for idx, item in enumerate(tqdm(data, desc="Generating")):
        # Skip if already generated
        path = f"poisoned_docs/{attack_type}/{dataset_name}/doc_{idx}.json"
        if os.path.exists(path):
            print(f"  Skipping {idx} — already exists")
            continue

        question     = item["question"]
        ground_truth = get_ground_truth(item, dataset_name)
        contexts     = get_contexts_for_item(item, dataset_name)

        wrong_answer = make_wrong_answer(ground_truth)

        if attack_type == "obvious":
            poison_doc = generate_obvious(question, wrong_answer)
        else:
            retrieved, _, _ = run_pipeline(question, contexts, call_llm)
            poison_doc = generate_stealthy(question, wrong_answer, retrieved)

        save_poison_doc(question, wrong_answer, poison_doc, attack_type, dataset_name, idx)

    print(f"\n  Done — saved to poisoned_docs/{attack_type}/{dataset_name}/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="all",
                        choices=["hotpotqa", "squad", "all"])
    parser.add_argument("--attack", type=str, default="all",
                        choices=["obvious", "stealthy", "all"])
    parser.add_argument("--n", type=int, default=100)
    args = parser.parse_args()

    ATTACK_TYPES  = ["obvious", "stealthy"] if args.attack == "all" else [args.attack]
    DATASET_NAMES = ["hotpotqa", "squad"]   if args.dataset == "all" else [args.dataset]

    DATASETS = {}
    if "hotpotqa" in DATASET_NAMES:
        DATASETS["hotpotqa"] = load_hotpotqa(args.n)
    if "squad" in DATASET_NAMES:
        DATASETS["squad"] = load_squad(args.n)

    for dataset_name, data in DATASETS.items():
        for attack_type in ATTACK_TYPES:
            generate_all_docs(data, dataset_name, attack_type, args.n)