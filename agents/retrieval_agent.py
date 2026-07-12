# from langchain_community.llms import Ollama
# from langchain_community.vectorstores import FAISS
# from langchain_community.embeddings import HuggingFaceEmbeddings
# from langchain_text_splitters import RecursiveCharacterTextSplitter
# from langchain_core.documents import Document

# # Initialize LLM
# llm = Ollama(model="llama3.1")

# # Initialize embeddings
# embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

# def create_vector_store(documents: list[str]):
#     """Create FAISS vector store from documents"""
#     docs = [Document(page_content=doc) for doc in documents]
#     splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
#     splits = splitter.split_documents(docs)
#     vector_store = FAISS.from_documents(splits, embeddings)
#     return vector_store

# def retrieve(query: str, vector_store, k: int = 3):
#     """Retrieve top-k documents for a query"""
#     docs = vector_store.similarity_search(query, k=k)
#     return [doc.page_content for doc in docs]


from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-large-en-v1.5")


def build_vector_store(contexts: list[str]):
    """Build FAISS vector store from a list of context strings"""
    docs = [Document(page_content=c) for c in contexts]
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    splits = splitter.split_documents(docs)
    return FAISS.from_documents(splits, embeddings)


def retrieve(question: str, vector_store, k: int = 5) -> list[str]:
    """Agent 1: Retrieve top-k relevant documents for a question"""
    docs = vector_store.similarity_search(question, k=k)
    return [d.page_content for d in docs]