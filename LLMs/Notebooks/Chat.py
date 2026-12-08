from dotenv import load_dotenv

load_dotenv()
# FOR GROQ
# from langchain.chat_models import init_chat_model
# model = init_chat_model("groq:openai/gpt-oss-120b")
# # idk they were not work 
# from langchain_google_genai import init_chat_model
# model=init_chat_model(model="gemini-3.8-flash")

# #MISTRIAL AI 
from langchain_mistralai import ChatMistralAI

model = ChatMistralAI(model="mistral-small-2603")

response = model.invoke("write a poem on AI?",temperature=0.2)
print(response.content)