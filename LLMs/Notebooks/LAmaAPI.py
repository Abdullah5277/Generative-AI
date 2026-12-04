from langchain_ollama import ChatOllama

model = ChatOllama(model="gpt-oss:20b")
response = model.invoke("write a poem on AI")
print(response.content)