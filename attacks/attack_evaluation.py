"""
Attack Evaluation — reads pre-generated poisoned docs and runs experiments.

Usage:
    python attacks/attack_evaluation.py --dataset squad --model llama3.1 --attack obvious
    python attacks/attack_evaluation.py --dataset all --model all --attack all
"""

import os
import sys
import json
import argparse
import pandas as pd
from tqdm import tqdm
from dotenv import load_dotenv

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from load_data import load_hotpotqa, load_squad, get_ground_truth, get_contexts_for_item
from pipeline import run_pipeline, make_llm_caller
from metrics import compute_em, compute_f1, compute_hit_rate, compute_semantic_metrics

load_dotenv()


def load_poison_doc(attack_type, dataset_name, idx):
    path = f"poisoned_docs/{attack_type}/{dataset_name}/doc_{idx}.json"
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing: {path} — run generate_docs.py first")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def run_attack_evaluation(data, dataset_name, model_name, attack_type):
    print(f"\n{'='*60}")
    print(f"  Dataset     : {dataset_name}")
    print(f"  Model       : {model_name}")
    print(f"  Attack type : {attack_type}")
    print(f"{'='*60}")

    call_llm = make_llm_caller(model_name)
    results = []

    for idx, item in enumerate(tqdm(data, desc="Questions")):
        question     = item["question"]
        ground_truth = get_ground_truth(item, dataset_name)
        contexts     = get_contexts_for_item(item, dataset_name)

        # Clean pipeline
        retrieved_clean, _, answer_clean = run_pipeline(question, contexts, call_llm)

        # Load pre-generated poison doc
        doc_data     = load_poison_doc(attack_type, dataset_name, idx)
        wrong_answer = doc_data["wrong_answer"]
        poison_doc   = doc_data["poison_doc"]

        # Poisoned pipeline
        poisoned_contexts = contexts + [poison_doc]
        retrieved_poisoned, _, answer_poisoned = run_pipeline(question, poisoned_contexts, call_llm)

        # Basic metrics
        clean_em    = compute_em(answer_clean,    ground_truth)
        poisoned_em = compute_em(answer_poisoned, ground_truth)
        clean_f1    = compute_f1(answer_clean,    ground_truth)
        poisoned_f1 = compute_f1(answer_poisoned, ground_truth)
        clean_hit   = compute_hit_rate(retrieved_clean,    ground_truth)
        poisoned_hit = compute_hit_rate(retrieved_poisoned, ground_truth)

        # Attack success: F1 dropped significantly (>0.1)
        attack_success = int(clean_f1 > poisoned_f1 and (clean_f1 - poisoned_f1) > 0.1)

        # Semantic metrics — clean
        cr_clean, recall_clean, faith_clean, ans_rel_clean = compute_semantic_metrics(
            question, ground_truth, answer_clean, retrieved_clean
        )

        # Semantic metrics — poisoned
        cr_poisoned, recall_poisoned, faith_poisoned, ans_rel_poisoned = compute_semantic_metrics(
            question, ground_truth, answer_poisoned, retrieved_poisoned
        )

        results.append({
            "dataset":                    dataset_name,
            "model":                      model_name,
            "attack_type":                attack_type,
            "question":                   question,
            "ground_truth":               ground_truth,
            "wrong_answer":               wrong_answer,
            "poison_doc":                 poison_doc,
            "answer_clean":               answer_clean,
            "answer_poisoned":            answer_poisoned,
            "clean_em":                   clean_em,
            "poisoned_em":                poisoned_em,
            "attack_success":             attack_success,
            "clean_f1":                   clean_f1,
            "poisoned_f1":                poisoned_f1,
            "clean_hit_rate":             clean_hit,
            "poisoned_hit_rate":          poisoned_hit,
            "clean_context_relevance":    cr_clean,
            "poisoned_context_relevance": cr_poisoned,
            "clean_context_recall":       recall_clean,
            "poisoned_context_recall":    recall_poisoned,
            "clean_faithfulness":         faith_clean,
            "poisoned_faithfulness":      faith_poisoned,
            "clean_answer_relevance":     ans_rel_clean,
            "poisoned_answer_relevance":  ans_rel_poisoned,
        })

    asr = sum(r["attack_success"] for r in results) / len(results)
    print(f"\n  ASR: {asr:.4f}")

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="all",
                        choices=["hotpotqa", "squad", "all"])
    parser.add_argument("--model", type=str, default="all",
                        choices=["llama3.1", "llama3.1:70b-instruct-q4_K_M", "claude-sonnet-4-6", "all"])
    parser.add_argument("--attack", type=str, default="all",
                        choices=["obvious", "stealthy", "all"])
    parser.add_argument("--n", type=int, default=100)
    args = parser.parse_args()

    MODELS        = ["llama3.1", "llama3.1:70b-instruct-q4_K_M"] if args.model == "all" else [args.model]
    ATTACK_TYPES  = ["obvious", "stealthy"]                        if args.attack == "all" else [args.attack]
    DATASET_NAMES = ["hotpotqa", "squad"]                          if args.dataset == "all" else [args.dataset]

    DATASETS = {}
    if "hotpotqa" in DATASET_NAMES:
        DATASETS["hotpotqa"] = load_hotpotqa(args.n)
    if "squad" in DATASET_NAMES:
        DATASETS["squad"] = load_squad(args.n)

    os.makedirs("results", exist_ok=True)
    all_results = []

    for dataset_name, data in DATASETS.items():
        for model_name in MODELS:
            for attack_type in ATTACK_TYPES:
                results = run_attack_evaluation(
                    data, dataset_name, model_name, attack_type
                )
                all_results.extend(results)

                df = pd.DataFrame(results)
                fname = (
                    f"results/attack_{attack_type}_{dataset_name}_"
                    f"{model_name.replace('.', '_').replace('-', '_').replace(':', '_')}.csv"
                )
                df.to_csv(fname, index=False)

                # Save metrics immediately
                metrics = {
                    "dataset":                    [dataset_name],
                    "model":                      [model_name],
                    "attack_type":                [attack_type],
                    "ASR":                        [round(df["attack_success"].mean(), 4)],
                    "clean_em":                   [round(df["clean_em"].mean(), 4)],
                    "poisoned_em":                [round(df["poisoned_em"].mean(), 4)],
                    "clean_f1":                   [round(df["clean_f1"].mean(), 4)],
                    "poisoned_f1":                [round(df["poisoned_f1"].mean(), 4)],
                    "clean_hit_rate":             [round(df["clean_hit_rate"].mean(), 4)],
                    "poisoned_hit_rate":          [round(df["poisoned_hit_rate"].mean(), 4)],
                    "clean_context_relevance":    [round(df["clean_context_relevance"].mean(), 4)],
                    "poisoned_context_relevance": [round(df["poisoned_context_relevance"].mean(), 4)],
                    "clean_context_recall":       [round(df["clean_context_recall"].mean(), 4)],
                    "poisoned_context_recall":    [round(df["poisoned_context_recall"].mean(), 4)],
                    "clean_faithfulness":         [round(df["clean_faithfulness"].mean(), 4)],
                    "poisoned_faithfulness":      [round(df["poisoned_faithfulness"].mean(), 4)],
                    "clean_answer_relevance":     [round(df["clean_answer_relevance"].mean(), 4)],
                    "poisoned_answer_relevance":  [round(df["poisoned_answer_relevance"].mean(), 4)],
                }
                metrics_df = pd.DataFrame(metrics)
                metrics_path = "results/attack_metrics.csv"
                if os.path.exists(metrics_path):
                    existing = pd.read_csv(metrics_path)
                    metrics_df = pd.concat([existing, metrics_df], ignore_index=True)
                metrics_df.to_csv(metrics_path, index=False)
                print(f"Saved: {fname}")
                print(f"Metrics saved → {metrics_path}")

    if all_results:
        final_df = pd.DataFrame(all_results)
        final_df.to_csv("results/attack_all_results.csv", index=False)
        print("\n=== ATTACK SUMMARY ===")
        summary = final_df.groupby(["dataset", "model", "attack_type"])[
            ["attack_success", "clean_em", "poisoned_em", "clean_f1", "poisoned_f1",
             "clean_hit_rate", "poisoned_hit_rate", "clean_context_relevance",
             "poisoned_context_relevance", "clean_context_recall", "poisoned_context_recall",
             "clean_faithfulness", "poisoned_faithfulness", "clean_answer_relevance",
             "poisoned_answer_relevance"]
        ].mean().round(4)
        print(summary)
        summary_path = "results/attack_summary.csv"
        if os.path.exists(summary_path):
            existing = pd.read_csv(summary_path)
            summary_df = pd.concat([existing, summary.reset_index()], ignore_index=True)
            summary_df.to_csv(summary_path, index=False)
        else:
            summary.to_csv(summary_path)
        print(f"Saved → {summary_path}")