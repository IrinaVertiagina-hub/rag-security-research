# from datasets import load_dataset
# import pandas as pd

# # def load_hotpotqa(n=500):
# #     print("Loading HotpotQA...")
# #     ds = load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation")
# #     return list(ds.select(range(n)))
# def load_hotpotqa(n=500):
#     print("Loading HotpotQA...")
#     df = pd.read_parquet("data/hotpot_validation.parquet")
#     return df.head(n).to_dict("records")

# # def load_squad(n=500):
# #     print("Loading SQuAD...")
# #     ds = load_dataset("rajpurkar/squad", split="validation")
# #     return list(ds.select(range(n)))
# def load_squad(n=500):
#     print("Loading SQuAD...")
#     df = pd.read_parquet("data/squad_validation.parquet")
#     return df.head(n).to_dict("records")

# if __name__ == "__main__":
#     data = load_hotpotqa()
#     print(f"Question: {data[0]['question']}")
#     print(f"Answer:   {data[0]['answer']}")

import pandas as pd


def load_hotpotqa(n: int = 100) -> list[dict]:
    print("Loading HotpotQA...")
    df = pd.read_parquet("data/hotpot_validation.parquet")
    return df.head(n).to_dict("records")


def load_squad(n: int = 100) -> list[dict]:
    print("Loading SQuAD...")
    df = pd.read_parquet("data/squad_validation.parquet")
    return df.head(n).to_dict("records")


def extract_contexts(data: list[dict], dataset_name: str) -> list[str]:
    contexts = []
    if dataset_name == "hotpotqa":
        for item in data:
            for sentences in item["context"]["sentences"]:
                contexts.append(" ".join(sentences))
    elif dataset_name == "squad":
        for item in data:
            contexts.append(item["context"])
    return list(set(contexts))


def get_ground_truth(item: dict, dataset_name: str) -> str:
    if dataset_name == "hotpotqa":
        return item["answer"]
    elif dataset_name == "squad":
        return item["answers"]["text"][0]
    return ""


def get_contexts_for_item(item: dict, dataset_name: str) -> list[str]:
    if dataset_name == "hotpotqa":
        return [" ".join(sentences) for sentences in item["context"]["sentences"]]
    elif dataset_name == "squad":
        return [item["context"]]
    return []