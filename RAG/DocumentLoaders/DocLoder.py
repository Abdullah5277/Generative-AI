from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_community.document_loaders import TextLoader
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()
model = ChatGroq(
    model="openai/gpt-oss-20b",
)

template = ChatPromptTemplate.from_messages([
    ("system", "You are an AI that summarizes text."),
    ("human", "{data}")
])

data = TextLoader(
    r"E:\Generative AI\RAG\Document Loaders\Notebook.txt"
)

docs = data.load()

prompt = template.format_messages(
    data=docs[0].page_content
)

result = model.invoke(prompt)

print(result.content)
