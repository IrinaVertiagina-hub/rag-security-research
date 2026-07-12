import os
import anthropic
from langchain_community.llms import Ollama

from agents.retrieval_agent import build_vector_store, retrieve
from agents.analysis_agent import analyze
from agents.synthesis_agent import synthesize


def make_llm_caller(model_name: str):
    """Return a call_llm function for the given model"""
    if model_name.startswith("claude"):
        client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
        def call_llm(prompt: str) -> str:
            response = client.messages.create(
                model=model_name,
                max_tokens=512,
                messages=[{"role": "user", "content": prompt}]
            )
            return response.content[0].text
    else:
        llm = Ollama(model=model_name,temperature=0)
        def call_llm(prompt: str) -> str:
            return llm.invoke(prompt)

    return call_llm


def run_pipeline(question: str, contexts: list[str], call_llm) -> tuple[list[str], str, str]:
    """Run the full 3-agent pipeline for a single question"""
    # Agent 1 — Retrieve
    vector_store = build_vector_store(contexts)
    retrieved = retrieve(question, vector_store)

    # Agent 2 — Analyze
    analysis = analyze(question, retrieved, call_llm)

    # Agent 3 — Synthesize
    answer = synthesize(question, analysis, call_llm)

    return retrieved, analysis, answer