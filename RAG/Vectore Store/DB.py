from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document
from dotenv import load_dotenv
docs=load_dotenv()
# Hugging Face embedding model

documents = [
    Document(
        page_content="Python is a high-level programming language. "
                     "It is widely used in AI, machine learning, and web development.",
        metadata={
            "source": "python.txt",
            "page": 1,
            "category": "Programming"
        }
    ),

    Document(
        page_content="Machine learning is a branch of artificial intelligence "
                     "that enables computers to learn from data and make predictions.",
        metadata={
            "source": "machine_learning.txt",
            "page": 2,
            "category": "Artificial Intelligence"
        }
    ),

    Document(
        page_content="Vector databases store numerical embeddings and allow "
                     "semantic similarity searches for RAG applications.",
        metadata={
            "source": "vector_database.txt",
            "page": 3,
            "category": "Database"
        }
    )
]

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)
vector_store=Chroma.from_documents(
    documents=documents,
    embedding=embeddings,
    persist_directory="chroma-db"
) 


result=vector_store.similarity_search("What is Machine Learning",k=2)
for r in result:
    print(r)
    
retiver=vector_store.as_retriever()
docs=retiver.invoke("what is python  ")
for d in docs:
    print(d.page_content) 