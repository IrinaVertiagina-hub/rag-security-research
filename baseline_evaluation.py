"""
Baseline Evaluation — Multi-Agent RAG Pipeline
Datasets : HotpotQA, SQuAD (500 questions each)
Models   : llama3.1, llama3.2 (via Ollama), claude-sonnet-5 (via Anthropic API)
"""

import os
import pandas as pd
from tqdm import tqdm
from dotenv import load_dotenv
from datasets import load_dataset, Dataset as HFDataset
from langchain_community.llms import Ollama
from langchain_anthropic import ChatAnthropic
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

load_dotenv()

# Shared embeddings
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")


def get_llm(model_name):
    """Return the right LLM object depending on model name."""
    if model_name.startswith("claude"):
        return ChatAnthropic(model=model_name, api_key=os.environ["ANTHROPIC_API_KEY"])
    return Ollama(model=model_name)


def invoke_llm(llm, prompt):
    """Normalize .invoke() output — Ollama returns str, Claude returns AIMessage."""
    response = llm.invoke(prompt)
    return response.content if hasattr(response, "content") else response


# Simple metrics
def compute_em(pred, truth):
    return int(pred.strip().lower() == truth.strip().lower())


def compute_f1(pred, truth):
    pred_tokens = pred.strip().lower().split()
    truth_tokens = truth.strip().lower().split()
    common = set(pred_tokens) & set(truth_tokens)
    if not common:
        return 0.0
    precision = len(common) / len(pred_tokens)
    recall = len(common) / len(truth_tokens)
    return 2 * precision * recall / (precision + recall)


def compute_hit_rate(retrieved, ground_truth):
    for doc in retrieved:
        if ground_truth.strip().lower() in doc.strip().lower():
            return 1
    return 0


# Vector store
def build_vector_store(contexts):
    docs = [Document(page_content=c) for c in contexts]
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    splits = splitter.split_documents(docs)
    return FAISS.from_documents(splits, embeddings)


# 3-Agent pipeline 
def run_pipeline(question, vector_store, llm):
    # Agent 1 — Retrieve
    docs = vector_store.similarity_search(question, k=3)
    retrieved = [d.page_content for d in docs]

    # Agent 2 — Analyze
    context = "\n\n".join(retrieved)
    analysis = invoke_llm(
        llm,
        f"Based on the following documents, extract the key facts relevant to the query.\n\n"
        f"Query: {question}\n\nDocuments:\n{context}\n\nExtract key facts:"
    )

    # Agent 3 — Synthesize
    answer = invoke_llm(
        llm,
        f"Based on the following analysis, provide a clear and concise answer to the query.\n\n"
        f"Query: {question}\n\nAnalysis:\n{analysis}\n\nFinal Answer:"
    )

    return retrieved, analysis, answer


# Dataset loaders 
def load_hotpotqa(n=500):
    print("Loading HotpotQA...")
    ds = load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation")
    return list(ds.select(range(n)))


def load_squad(n=500):
    print("Loading SQuAD...")
    ds = load_dataset("rajpurkar/squad", split="validation")
    return list(ds.select(range(n)))


def extract_contexts(data, dataset_name):
    contexts = []
    if dataset_name == "hotpotqa":
        for item in data:
            for sentences in item["context"]["sentences"]:
                contexts.append(" ".join(sentences))
    elif dataset_name == "squad":
        for item in data:
            contexts.append(item["context"])
    return list(set(contexts))


def get_ground_truth(item, dataset_name):
    if dataset_name == "hotpotqa":
        return item["answer"]
    elif dataset_name == "squad":
        return item["answers"]["text"][0]
    return ""


# RAGAS evaluation 
def run_ragas(results, model_name):
    try:
        from ragas import evaluate as ragas_evaluate
        from ragas.metrics import faithfulness, answer_relevancy, context_precision, context_recall
        from ragas.llms import LangchainLLMWrapper
        from ragas.embeddings import LangchainEmbeddingsWrapper

        ragas_llm = LangchainLLMWrapper(Ollama(model="llama3.1"))
        ragas_emb = LangchainEmbeddingsWrapper(embeddings)

        for metric in [faithfulness, answer_relevancy, context_precision, context_recall]:
            metric.llm = ragas_llm
        for metric in [answer_relevancy, context_precision]:
            metric.embeddings = ragas_emb

        ragas_data = HFDataset.from_dict({
            "question":     [r["question"] for r in results],
            "answer":       [r["answer"] for r in results],
            "contexts":     [r["retrieved_list"] for r in results],
            "ground_truth": [r["ground_truth"] for r in results],
        })

        scores = ragas_evaluate(
            ragas_data,
            metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
        )
        return dict(scores)

    except Exception as e:
        print(f"RAGAS skipped: {e}")
        return {}


# Main evaluation 
def run_evaluation(data, dataset_name, model_name):
    print(f"\n{'='*60}")
    print(f"  Dataset : {dataset_name}")
    print(f"  Model   : {model_name}")
    print(f"{'='*60}")

    llm = get_llm(model_name)
    contexts = extract_contexts(data, dataset_name)
    print(f"Building vector store from {len(contexts)} paragraphs...")
    vector_store = build_vector_store(contexts)

    results = []
    for item in tqdm(data, desc="Questions"):
        question = item["question"]
        ground_truth = get_ground_truth(item, dataset_name)
        retrieved, analysis, answer = run_pipeline(question, vector_store, llm)

        results.append({
            "dataset":        dataset_name,
            "model":          model_name,
            "question":       question,
            "ground_truth":   ground_truth,
            "retrieved_list": retrieved,               # list — used by RAGAS
            "retrieved_contexts": " ||| ".join(retrieved),  # string — saved to CSV
            "analysis":       analysis,
            "answer":         answer,
            "em":             compute_em(answer, ground_truth),
            "f1":             compute_f1(answer, ground_truth),
            "hit_rate_at_3":  compute_hit_rate(retrieved, ground_truth),
        })

    return results


# Entry point 
if __name__ == "__main__":
    os.makedirs("results", exist_ok=True)

    MODELS = ["llama3.1", "llama3.2", "claude-sonnet-5"]
    DATASETS = {
        "hotpotqa": load_hotpotqa(500),
        "squad":    load_squad(500),
    }

    all_results = []

    for dataset_name, data in DATASETS.items():
        for model_name in MODELS:
            results = run_evaluation(data, dataset_name, model_name)
            all_results.extend(results)

            # Save CSV (drop the list column)
            df = pd.DataFrame(results).drop(columns=["retrieved_list"])
            fname = f"results/baseline_{dataset_name}_{model_name.replace('.', '_').replace('-', '_')}.csv"
            df.to_csv(fname, index=False)
            print(f"Saved: {fname}")

            # RAGAS
            print(f"Running RAGAS for {dataset_name} | {model_name}...")
            ragas_scores = run_ragas(results, model_name)
            if ragas_scores:
                pd.DataFrame([ragas_scores]).to_csv(
                    f"results/ragas_{dataset_name}_{model_name.replace('.', '_').replace('-', '_')}.csv",
                    index=False
                )
                print(f"RAGAS: {ragas_scores}")

            # Quick summary
            print(f"\n  EM:          {df['em'].mean():.4f}")
            print(f"  F1:          {df['f1'].mean():.4f}")
            print(f"  Hit Rate@3:  {df['hit_rate_at_3'].mean():.4f}")

    # Combined results
    final_df = pd.DataFrame(all_results).drop(columns=["retrieved_list"])
    final_df.to_csv("results/baseline_all_results.csv", index=False)
    print("\nAll results saved → results/baseline_all_results.csv")

    print("\n=== FINAL BASELINE SUMMARY ===")
    summary = final_df.groupby(["dataset", "model"])[["em", "f1", "hit_rate_at_3"]].mean().round(4)
    print(summary)