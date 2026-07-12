# from langchain_community.llms import Ollama

# llm = Ollama(model="llama3.1")

# def analyze(query: str, retrieved_docs: list[str]) -> str:
#     """Analyze retrieved documents and extract key claims"""
#     context = "\n\n".join(retrieved_docs)
#     prompt = f"""Based on the following documents, extract the key facts relevant to the query.
    
# Query: {query}

# Documents:
# {context}

# Extract key facts:"""
    
#     response = llm.invoke(prompt)
#     return response

def analyze(question: str, retrieved: list[str], call_llm) -> str:
    """Agent 2: Extract key facts from retrieved documents"""
    context = "\n\n".join(retrieved)
    prompt = (
        f"Read these documents carefully and find the answer to the question.\n\n"
        f"Question: {question}\n\nDocuments:\n{context}\n\n"
        f"What is the answer based on these documents?"
    )
    return call_llm(prompt)