from langchain_community.llms import Ollama

llm = Ollama(model="llama3.1")

def synthesize(query: str, analysis: str) -> str:
    """Generate final answer based on analysis"""
    prompt = f"""Based on the following analysis, provide a clear and concise answer to the query.

Query: {query}

Analysis:
{analysis}

Final Answer:"""
    
    response = llm.invoke(prompt)
    return response