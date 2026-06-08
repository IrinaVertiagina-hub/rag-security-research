import pandas as pd

print("Loading HotpotQA...")
df = pd.read_parquet("data/validation-00000-of-00001.parquet")

print(f"Loaded {len(df)} questions")
print(f"\nExample:")
print(f"Question: {df.iloc[0]['question']}")
print(f"Answer: {df.iloc[0]['answer']}")