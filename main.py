from agents.retrieval_agent import create_vector_store, retrieve
from agents.analysis_agent import analyze
from agents.synthesis_agent import synthesize

# Test documents
documents = [
    "The capital of France is Paris. Paris is located in northern France.",
    "Paris has a population of over 2 million people in the city proper.",
    "The Eiffel Tower is located in Paris and was built in 1889.",
    "France is a country in Western Europe with a population of 67 million.",
]

# Test query
query = "What is the capital of France?"

# Run pipeline
print("=== RAG Pipeline Test ===")
print(f"Query: {query}\n")

# Step 1: Retrieve
vector_store = create_vector_store(documents)
retrieved = retrieve(query, vector_store)
print(f"Step 1 - Retrieved {len(retrieved)} documents")

# Step 2: Analyzels

analysis = analyze(query, retrieved)
print(f"Step 2 - Analysis done")

# Step 3: Synthesize
answer = synthesize(query, analysis)
print(f"Step 3 - Final Answer: {answer}")