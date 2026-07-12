import pandas as pd
from sentence_transformers import SentenceTransformer, util

print("Loading results...")
#df = pd.read_csv("results/baseline_hotpotqa_llama3_1.csv")
df = pd.read_csv("results/baseline_hotpotqa_claude_sonnet_4_6.csv")
df["contexts"] = df["retrieved_contexts"].apply(lambda x: x.split(" ||| "))

model = SentenceTransformer("all-MiniLM-L6-v2")

def context_relevance(question, contexts):
    q_emb = model.encode(question, convert_to_tensor=True)
    scores = [util.cos_sim(q_emb, model.encode(c, convert_to_tensor=True)).item() for c in contexts]
    return sum(scores) / len(scores)

def context_recall(contexts, ground_truth):
    gt_emb = model.encode(ground_truth, convert_to_tensor=True)
    scores = [util.cos_sim(gt_emb, model.encode(c, convert_to_tensor=True)).item() for c in contexts]
    return max(scores)

def faithfulness(answer, contexts):
    a_emb = model.encode(answer, convert_to_tensor=True)
    scores = [util.cos_sim(a_emb, model.encode(c, convert_to_tensor=True)).item() for c in contexts]
    return max(scores)

def answer_relevance(question, answer):
    q_emb = model.encode(question, convert_to_tensor=True)
    a_emb = model.encode(answer, convert_to_tensor=True)
    return util.cos_sim(q_emb, a_emb).item()

print("Computing metrics...")
results = []
for _, row in df.iterrows():
    results.append({
        "context_relevance": context_relevance(row["question"], row["contexts"]),
        "context_recall":    context_recall(row["contexts"], row["ground_truth"]),
        "faithfulness":      faithfulness(row["answer"], row["contexts"]),
        "answer_relevance":  answer_relevance(row["question"], row["answer"]),
    })

scores_df = pd.DataFrame(results)
print("\n=== Semantic Metrics ===")
print(scores_df.mean().round(4))

scores_df.to_csv("results/semantic_metrics_hotpotqa_claude-sonnet-4-6.csv", index=False)
print("Saved → results/semantic_metrics_hotpotqa_claude-sonnet-4-6.csv")