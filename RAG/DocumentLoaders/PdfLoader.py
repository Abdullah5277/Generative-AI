# from langchain_community.document_loaders import PyPDFLoader

# data =PyPDFLoader(r"E:\Generative AI\RAG\Document Loaders\CN.pdf")

# docs=data.load()
# # print(docs)
# print(len(docs))

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_community.document_loaders import TextLoader,PyPDFLoader
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()
model = ChatGroq(
    model="openai/gpt-oss-20b",
)

template = ChatPromptTemplate.from_messages([
    ("system", "You are an AI that summarizes text."),
    ("human", "{data}")
])

data = PyPDFLoader(
    r"E:\Generative AI\RAG\Document Loaders\CN.pdf"
)

docs = data.load()

prompt = template.format_messages(
    data=docs
)

result = model.invoke(prompt)

print(result.content)
