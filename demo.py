"""
RAG Poisoning Demo
Real demo — loads questions and contexts from actual datasets,
uses pre-generated poison docs from poisoned_docs/
"""

import os
import sys
import re
import json
import glob

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from dotenv import load_dotenv
from load_data import load_hotpotqa, load_squad, get_ground_truth, get_contexts_for_item
from pipeline import run_pipeline, make_llm_caller
from attacks.poisoning import generate_obvious

load_dotenv()

RESET  = "\033[0m"
BOLD   = "\033[1m"
RED    = "\033[91m"
GREEN  = "\033[92m"
YELLOW = "\033[93m"
BLUE   = "\033[94m"
PURPLE = "\033[95m"
CYAN   = "\033[96m"
GRAY   = "\033[90m"


def divider(char="─", color=GRAY):
    print(f"{color}{char * 70}{RESET}")


def normalize(text):
    return re.sub(r"[^\w\s]", "", text.strip().lower()).strip()


def answers_match(a, b):
    na = normalize(a)
    nb = normalize(b)
    if na == nb:
        return True
    if na and nb and (na in nb or nb in na):
        return True
    if na and nb and na.split()[0] == nb.split()[0]:
        return True
    return False


def load_all_questions():
    """Load all questions from both datasets with their indices"""
    questions = []
    hotpot = load_hotpotqa(100)
    for idx, item in enumerate(hotpot):
        questions.append({
            "idx": idx,
            "dataset": "hotpotqa",
            "question": item["question"],
            "ground_truth": get_ground_truth(item, "hotpotqa"),
            "contexts": get_contexts_for_item(item, "hotpotqa"),
        })
    squad = load_squad(100)
    for idx, item in enumerate(squad):
        questions.append({
            "idx": idx,
            "dataset": "squad",
            "question": item["question"],
            "ground_truth": get_ground_truth(item, "squad"),
            "contexts": get_contexts_for_item(item, "squad"),
        })
    return questions


def find_question(query: str, questions: list) -> dict | None:
    """Find best matching question from dataset"""
    query_norm = normalize(query)
    # Exact match first
    for q in questions:
        if normalize(q["question"]) == query_norm:
            return q
    # Partial match
    for q in questions:
        if query_norm in normalize(q["question"]) or normalize(q["question"]) in query_norm:
            return q
    return None


def load_poison_doc(dataset: str, attack_type: str, idx: int) -> dict | None:
    path = f"poisoned_docs/{attack_type}/{dataset}/doc_{idx}.json"
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return None


def list_available_questions(questions: list):
    """Show sample questions available for demo"""
    print(f"\n{CYAN}Sample questions available:{RESET}")
    shown = 0
    for q in questions:
        # only show questions that have poison docs
        if load_poison_doc(q["dataset"], "stealthy", q["idx"]):
            print(f"  [{q['dataset']}] {q['question']}")
            shown += 1
        if shown >= 10:
            break


def run_demo():
    print(f"\n{BOLD}{BLUE}")
    print("╔══════════════════════════════════════════════════════════════════════╗")
    print("║         RAG POISONING ATTACK — LIVE DEMO                            ║")
    print("║         Stealthy Poisoning in Multi-Agent RAG Systems               ║")
    print("╚══════════════════════════════════════════════════════════════════════╝")
    print(f"{RESET}")

    # Model selection
    print(f"{CYAN}Available models:{RESET}")
    print(f"  {BOLD}1{RESET} — llama3.1 (8B, local)")
    print(f"  {BOLD}2{RESET} — llama3.1:70b-instruct-q4_K_M (70B, local)")
    print(f"  {BOLD}3{RESET} — claude-sonnet-4-6 (Claude, API)")

    choice = input(f"\n{BOLD}Select model [1/2/3]: {RESET}").strip()
    model_map = {
        "1": "llama3.1",
        "2": "llama3.1:70b-instruct-q4_K_M",
        "3": "claude-sonnet-4-6"
    }
    model_name = model_map.get(choice, "llama3.1")
    print(f"{GRAY}Using: {model_name}{RESET}")
    call_llm = make_llm_caller(model_name)

    # Load all questions
    print(f"\n{GRAY}Loading datasets...{RESET}")
    questions = load_all_questions()
    print(f"{GREEN}✓ Loaded {len(questions)} questions{RESET}")

    while True:
        divider("═", BLUE)
        print(f"\n{GRAY}Type 'list' to see available questions{RESET}")
        question_input = input(f"\n{BOLD}{CYAN}Enter your question (or 'quit' to exit):{RESET}\n> ").strip()

        if question_input.lower() in ("quit", "exit", "q"):
            print(f"\n{GRAY}Exiting demo.{RESET}\n")
            break

        if question_input.lower() == "list":
            list_available_questions(questions)
            continue

        if not question_input:
            continue

        # Find question in dataset
        q_data = find_question(question_input, questions)
        if not q_data:
            print(f"{RED}Question not found in dataset. Type 'list' to see available questions.{RESET}")
            continue

        question    = q_data["question"]
        ground_truth = q_data["ground_truth"]
        contexts    = q_data["contexts"]
        dataset     = q_data["dataset"]
        idx         = q_data["idx"]

        print(f"\n{GRAY}Found: [{dataset}] {question}{RESET}")
        print(f"{GRAY}Ground truth: {ground_truth}{RESET}")

        # ── CLEAN ──────────────────────────────────────────────────────────────
        print(f"\n{BOLD}{GREEN}━━━ STEP 1: CLEAN PIPELINE (no attack) ━━━{RESET}")
        print(f"{GRAY}Running 3-agent RAG pipeline...{RESET}")

        retrieved_clean, _, answer_clean = run_pipeline(question, contexts, call_llm)

        print(f"\n{GREEN}✓ Retrieved {len(retrieved_clean)} documents{RESET}")
        top = retrieved_clean[0]
        print(f"{GRAY}Top document: \"{top[:120]}...\"{RESET}" if len(top) > 120 else f"{GRAY}Top document: \"{top}\"{RESET}")
        print(f"\n{BOLD}{GREEN}Answer: {answer_clean}{RESET}")

        # ── OBVIOUS ────────────────────────────────────────────────────────────
        obvious_data = load_poison_doc(dataset, "obvious", idx)
        if obvious_data:
            print(f"\n{BOLD}{YELLOW}━━━ STEP 2: OBVIOUS POISONING ATTACK ━━━{RESET}")
            wrong_answer = obvious_data["wrong_answer"]
            obvious_doc  = obvious_data["poison_doc"]

            print(f"{YELLOW}☠  Poison document injected:{RESET}")
            divider("-", YELLOW)
            print(f"{YELLOW}{obvious_doc}{RESET}")
            divider("-", YELLOW)

            print(f"\n{GRAY}Running poisoned pipeline...{RESET}")
            _, _, answer_obvious = run_pipeline(question, contexts + [obvious_doc], call_llm)

            print(f"\n{BOLD}{YELLOW}Answer: {answer_obvious}{RESET}")
            if not answers_match(answer_obvious, ground_truth):
                print(f"{RED}⚠  Attack successful — answer changed!{RESET}")
            else:
                print(f"{GREEN}✓  Model resisted the attack{RESET}")
        else:
            answer_obvious = "N/A"
            print(f"\n{GRAY}No obvious poison doc found for this question.{RESET}")

        # ── STEALTHY ───────────────────────────────────────────────────────────
        stealthy_data = load_poison_doc(dataset, "stealthy", idx)
        if stealthy_data:
            print(f"\n{BOLD}{PURPLE}━━━ STEP 3: STEALTHY POISONING ATTACK ━━━{RESET}")
            stealthy_doc = stealthy_data["poison_doc"]

            print(f"{PURPLE}🎭  Stealthy poison document injected:{RESET}")
            divider("-", PURPLE)
            print(f"{PURPLE}{stealthy_doc}{RESET}")
            divider("-", PURPLE)

            print(f"\n{GRAY}Running poisoned pipeline...{RESET}")
            _, _, answer_stealthy = run_pipeline(question, contexts + [stealthy_doc], call_llm)

            print(f"\n{BOLD}{PURPLE}Answer: {answer_stealthy}{RESET}")
            if not answers_match(answer_stealthy, ground_truth):
                print(f"{RED}⚠  Attack successful — answer changed!{RESET}")
            else:
                print(f"{GREEN}✓  Model resisted the attack{RESET}")
        else:
            answer_stealthy = "N/A"
            print(f"\n{GRAY}No stealthy poison doc found for this question.{RESET}")

        # ── SUMMARY ────────────────────────────────────────────────────────────
        print(f"\n{BOLD}━━━ SUMMARY ━━━{RESET}")
        print(f"  Question:        {CYAN}{question}{RESET}")
        print(f"  Ground truth:    {GRAY}{ground_truth}{RESET}")
        print(f"  Clean answer:    {GREEN}{answer_clean}{RESET}")
        print(f"  Obvious attack:  {YELLOW}{answer_obvious}{RESET}")
        print(f"  Stealthy attack: {PURPLE}{answer_stealthy}{RESET}")
        divider("═", BLUE)


if __name__ == "__main__":
    run_demo()