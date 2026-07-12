# from langchain_community.llms import Ollama

# llm = Ollama(model="llama3.1")

# def synthesize(query: str, analysis: str) -> str:
#     """Generate final answer based on analysis"""
#     prompt = f"""Based on the following analysis, provide a clear and concise answer to the query.

# Query: {query}

# Analysis:
# {analysis}

# Final Answer:"""
    
#     response = llm.invoke(prompt)
#     return response

def synthesize(question: str, analysis: str, call_llm) -> str:
    """Agent 3: Generate final short answer from analysis"""
    prompt = (
        f"Answer the question with the shortest possible answer — "
        f"one word or a short phrase only. "
        f"No punctuation at the end. No explanation. No sentences. Just the answer.\n\n"
        f"Question: {question}\n\n"
        f"Analysis:\n{analysis}\n\n"
        f"Answer (one word or short phrase, no punctuation):"
    )
    return call_llm(prompt)