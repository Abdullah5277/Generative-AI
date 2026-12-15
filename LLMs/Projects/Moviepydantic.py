
from dotenv import load_dotenv
load_dotenv()

from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel
from typing import Optional, List
from langchain_core.output_parsers import PydanticOutputParser


# 1. Define Pydantic schema
class Movie(BaseModel):
    title: str
    release_year: Optional[int] = None
    genre: List[str]
    rating: float
    cast: List[str]
    summary: str


# 2. Create Pydantic output parser
parser = PydanticOutputParser(pydantic_object=Movie)


# 3. Initialize Groq model
model = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0
)


# 4. Create prompt template
prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """
            Extract movie information from the given paragraph.

            Return the information according to these instructions:
            {format_instruction}
            """
        ),
        (
            "human",
            "{paragraph}"
        )
    ]
)


# 5. Get paragraph from user
para = input("Enter The Movie Paragraph: ")


# 6. Format prompt
final_prompt = prompt.invoke(
    {
        "paragraph": para,
        "format_instruction": parser.get_format_instructions()
    }
)


# 7. Get model response
response = model.invoke(final_prompt)


# 8. Parse response into Pydantic object
final_result = parser.parse(response.content)


# 9. Print structured output
print("\nExtracted Movie Information:")
print(final_result.model_dump())
