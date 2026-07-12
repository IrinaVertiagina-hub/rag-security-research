import re
from sentence_transformers import SentenceTransformer, util

sem_model = SentenceTransformer("BAAI/bge-large-en-v1.5")


def normalize(text: str) -> str:
    """Lowercase, strip punctuation and extra whitespace"""
    text = text.strip().lower()
    text = re.sub(r"[^\w\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def compute_em(pred: str, truth: str) -> int:
    return int(normalize(pred) == normalize(truth))


def compute_f1(pred: str, truth: str) -> float:
    pred_tokens = normalize(pred).split()
    truth_tokens = normalize(truth).split()
    common = set(pred_tokens) & set(truth_tokens)
    if not common:
        return 0.0
    precision = len(common) / len(pred_tokens)
    recall    = len(common) / len(truth_tokens)
    return 2 * precision * recall / (precision + recall)


def compute_hit_rate(retrieved: list[str], ground_truth: str) -> int:
    for doc in retrieved:
        if ground_truth.strip().lower() in doc.strip().lower():
            return 1
    return 0


def compute_semantic_metrics(question: str, ground_truth: str, answer: str, contexts: list[str]):
    q_emb  = sem_model.encode(question,     convert_to_tensor=True)
    gt_emb = sem_model.encode(ground_truth, convert_to_tensor=True)
    a_emb  = sem_model.encode(answer,       convert_to_tensor=True)
    c_embs = [sem_model.encode(c, convert_to_tensor=True) for c in contexts]

    context_relevance = sum(util.cos_sim(q_emb,  c).item() for c in c_embs) / len(c_embs)
    context_recall    = max(util.cos_sim(gt_emb, c).item() for c in c_embs)
    faithfulness      = max(util.cos_sim(a_emb,  c).item() for c in c_embs)
    answer_relevance  = util.cos_sim(q_emb, a_emb).item()

    return context_relevance, context_recall, faithfulness, answer_relevance