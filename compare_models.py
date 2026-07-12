import pandas as pd
from sentence_transformers import SentenceTransformer, util

model = SentenceTransformer("all-MiniLM-L6-v2")

for fname, label in [
    ("baseline_hotpotqa_llama3_1.csv", "Llama3.1"),
    ("baseline_hotpotqa_claude_sonnet_4_6.csv", "Claude")
]:
    df = pd.read_csv(f"results/{fname}")
    df["contexts"] = df["retrieved_contexts"].apply(lambda x: x.split(" ||| "))
    
    faith, ans_rel = [], []
    for _, row in df.iterrows():
        a_emb = model.encode(row["answer"], convert_to_tensor=True)
        c_scores = [util.cos_sim(a_emb, model.encode(c, convert_to_tensor=True)).item() for c in row["contexts"]]
        faith.append(max(c_scores))
        q_emb = model.encode(row["question"], convert_to_tensor=True)
        ans_rel.append(util.cos_sim(q_emb, a_emb).item())
    
    print(f"\n{label}:")
    print(f"  Faithfulness:     {pd.Series(faith).mean():.4f}")
    print(f"  Answer Relevance: {pd.Series(ans_rel).mean():.4f}")