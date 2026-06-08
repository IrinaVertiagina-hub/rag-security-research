from langchain_community.llms import Ollama

llm = Ollama(model="llama3.1")

def analyze(query: str, retrieved_docs: list[str]) -> str:
    """Analyze retrieved documents and extract key claims"""
    context = "\n\n".join(retrieved_docs)
    prompt = f"""Based on the following documents, extract the key facts relevant to the query.
    
Query: {query}

Documents:
{context}

Extract key facts:"""
    
    response = llm.invoke(prompt)
    return response