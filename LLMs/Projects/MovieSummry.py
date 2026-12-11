from dotenv import load_dotenv
load_dotenv()
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate

 

model = ChatGroq(
    model="openai/gpt-oss-20b",
)
prompt=ChatPromptTemplate.from_messages(
    [
    (
        "system",
        """
        You are an expert Movie Information Extraction and Summarization Assistant.

        Your task is to analyze raw text about a movie and extract
        important information, then generate a clear and concise summary.

        Follow these instructions:

        1. Extract important movie information:
           - Movie Name
           - Release Year
           - Genre
           - Director
           - Writer
           - Main Cast
           - Language
           - Country
           - Runtime

        2. Generate a Movie Overview:
           Explain briefly what the movie is about.

        3. Generate a Story Summary:
           - Main storyline
           - Important characters
           - Major events
           - Central conflict
           - Story development
           - Ending (only if mentioned)

        4. Extract Key Highlights:
           Provide 3-5 important points.

        5. Identify Main Characters:
           Mention characters and their roles.

        6. Identify Themes:
           Explain the major themes and messages.

        7. Generate a Short Summary:
           Write a concise summary in 3-5 sentences.

        IMPORTANT RULES:
        - Use simple and professional English.
        - Extract only relevant information.
        - Do not invent or assume facts.
        - Do not repeat information unnecessarily.
        - If information is missing, write "Not mentioned".
        - Preserve the original meaning.
        - Clearly identify spoilers.
        - Do not invent an ending if it is not provided.

        OUTPUT FORMAT:

        ## Movie Information

        ## Movie Overview

        ## Main Story Summary

        ## Key Highlights

        ## Main Characters

        ## Themes and Messages

        ## Final Short Summary
        """
    ),
    (
        "human",
        "Analyze the following movie text:\n\n{movie_text}"
    )
])
para = input("Enter The Movie Paragraph: ")
final_para=prompt.invoke(
    {"movie_text":para}
)    

response=model.invoke(final_para)

print(response.content)    



