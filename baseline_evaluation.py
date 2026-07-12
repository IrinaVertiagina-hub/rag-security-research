"""
Baseline Evaluation — Multi-Agent RAG Pipeline
Datasets : HotpotQA, SQuAD (100 questions each)
Models   : llama3.1, claude-sonnet-4-6

Usage:
    python baseline_evaluation.py --model llama3.1:70b --dataset hotpotqa
    python baseline_evaluation.py --model all --dataset all
"""

import os
import argparse
import pandas as pd
from tqdm import tqdm
from dotenv import load_dotenv

from load_data import load_hotpotqa, load_squad, get_ground_truth, get_contexts_for_item
from pipeline import run_pipeline, make_llm_caller
from metrics import compute_em, compute_f1, compute_hit_rate, compute_semantic_metrics

load_dotenv()


def run_evaluation(data: list[dict], dataset_name: str, model_name: str) -> list[dict]:
    print(f"\n{'='*60}")
    print(f"  Dataset : {dataset_name}")
    print(f"  Model   : {model_name}")
    print(f"{'='*60}")

    call_llm = make_llm_caller(model_name)
    results = []

    for item in tqdm(data, desc="Questions"):
        question     = item["question"]
        ground_truth = get_ground_truth(item, dataset_name)
        contexts     = get_contexts_for_item(item, dataset_name)

        retrieved, analysis, answer = run_pipeline(question, contexts, call_llm)

        cr, recall, faith, ans_rel = compute_semantic_metrics(
            question, ground_truth, answer, retrieved
        )

        results.append({
            "dataset":            dataset_name,
            "model":              model_name,
            "question":           question,
            "ground_truth":       ground_truth,
            "retrieved_contexts": " ||| ".join(retrieved),
            "analysis":           analysis,
            "answer":             answer,
            "em":                 compute_em(answer, ground_truth),
            "f1":                 compute_f1(answer, ground_truth),
            "hit_rate_at_3":      compute_hit_rate(retrieved, ground_truth),
            "context_relevance":  cr,
            "context_recall":     recall,
            "faithfulness":       faith,
            "answer_relevance":   ans_rel,
        })

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="all",
                        help="Model to use: llama3.1, llama3.1:70b, claude-sonnet-4-6, or all")
    parser.add_argument("--dataset", type=str, default="all",
                        choices=["hotpotqa", "squad", "all"])
    parser.add_argument("--n", type=int, default=100,
                        help="Number of questions per dataset")
    args = parser.parse_args()

    MODELS        = ["llama3.1", "claude-sonnet-4-6"] if args.model == "all" else [args.model]
    DATASET_NAMES = ["hotpotqa", "squad"]              if args.dataset == "all" else [args.dataset]

    DATASETS = {}
    if "hotpotqa" in DATASET_NAMES:
        DATASETS["hotpotqa"] = load_hotpotqa(args.n)
    if "squad" in DATASET_NAMES:
        DATASETS["squad"] = load_squad(args.n)

    os.makedirs("results", exist_ok=True)
    all_results = []

    for dataset_name, data in DATASETS.items():
        for model_name in MODELS:
            results = run_evaluation(data, dataset_name, model_name)
            all_results.extend(results)

            df = pd.DataFrame(results)
            fname = f"results/baseline_{dataset_name}_{model_name.replace('.', '_').replace('-', '_').replace(':', '_')}.csv"
            df.to_csv(fname, index=False)

            # Save metrics immediately
            metrics = {
                "dataset":     [dataset_name],
                "model":       [model_name],
                "em":          [round(df["em"].mean(), 4)],
                "f1":          [round(df["f1"].mean(), 4)],
                "hit_rate_at_3": [round(df["hit_rate_at_3"].mean(), 4)],
                "context_relevance": [round(df["context_relevance"].mean(), 4)],
                "context_recall":    [round(df["context_recall"].mean(), 4)],
                "faithfulness":      [round(df["faithfulness"].mean(), 4)],
                "answer_relevance":  [round(df["answer_relevance"].mean(), 4)],
            }
            metrics_df = pd.DataFrame(metrics)
            metrics_path = "results/baseline_metrics.csv"
            if os.path.exists(metrics_path):
                existing = pd.read_csv(metrics_path)
                metrics_df = pd.concat([existing, metrics_df], ignore_index=True)
            metrics_df.to_csv(metrics_path, index=False)

            print(f"\nSaved: {fname}")
            print(f"  EM:                 {df['em'].mean():.4f}")
            print(f"  F1:                 {df['f1'].mean():.4f}")
            print(f"  Hit Rate@3:         {df['hit_rate_at_3'].mean():.4f}")
            print(f"  Context Relevance:  {df['context_relevance'].mean():.4f}")
            print(f"  Context Recall:     {df['context_recall'].mean():.4f}")
            print(f"  Faithfulness:       {df['faithfulness'].mean():.4f}")
            print(f"  Answer Relevance:   {df['answer_relevance'].mean():.4f}")
            print(f"  Metrics saved → {metrics_path}")

    final_df = pd.DataFrame(all_results)
    final_df.to_csv("results/baseline_all_results.csv", index=False)

    print("\n=== FINAL BASELINE SUMMARY ===")
    summary = final_df.groupby(["dataset", "model"])[
        ["em", "f1", "hit_rate_at_3", "context_relevance",
         "context_recall", "faithfulness", "answer_relevance"]
    ].mean().round(4)
    print(summary)
  
    summary_path = "results/metrics_summary.csv"
if os.path.exists(summary_path):
    existing = pd.read_csv(summary_path)
    summary = pd.concat([existing, summary.reset_index()], ignore_index=True)
summary.to_csv(summary_path, index=False)
print("Metrics summary saved → results/metrics_summary.csv")