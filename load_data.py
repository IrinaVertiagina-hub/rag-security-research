from datasets import load_dataset

def load_hotpotqa(n=500):
    print("Loading HotpotQA...")
    ds = load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation")
    return list(ds.select(range(n)))

def load_squad(n=500):
    print("Loading SQuAD...")
    ds = load_dataset("rajpurkar/squad", split="validation")
    return list(ds.select(range(n)))

if __name__ == "__main__":
    data = load_hotpotqa()
    print(f"Question: {data[0]['question']}")
    print(f"Answer:   {data[0]['answer']}")