
import streamlit as st
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel
from typing import Optional, List
from langchain_core.output_parsers import PydanticOutputParser


# Load environment variables
load_dotenv()


# 1. Define Pydantic Schema
class Movie(BaseModel):
    title: str
    release_year: Optional[int] = None
    genre: List[str]
    rating: float
    cast: List[str]
    summary: str


# 2. Create Output Parser
parser = PydanticOutputParser(pydantic_object=Movie)


# 3. Initialize Groq Model
model = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0
)


# 4. Create Prompt Template
prompt = ChatPromptTemplate.from_messages([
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
])


# 5. Streamlit UI
st.set_page_config(
    page_title="Movie Information Extractor",
    page_icon="🎬",
    layout="centered"
)

st.title("🎬 Movie Information Extractor")
st.write("Extract structured movie information using Generative AI, LangChain and Pydantic.")

st.divider()


# 6. User Input
para = st.text_area(
    "Enter Movie Paragraph:",
    placeholder="Enter a movie description here...",
    height=180
)


# 7. Extract Button
if st.button("Extract Movie Information", type="primary"):

    if not para.strip():
        st.warning("Please enter a movie paragraph first.")

    else:
        try:
            with st.spinner("Extracting movie information..."):

                # Format Prompt
                final_prompt = prompt.invoke({
                    "paragraph": para,
                    "format_instruction": parser.get_format_instructions()
                })

                # Get Model Response
                response = model.invoke(final_prompt)

                # Parse Response
                final_result = parser.parse(response.content)

            # 8. Display Results
            st.success("Movie information extracted successfully!")

            st.subheader("🎥 Movie Details")

            st.write("**Movie Title:**", final_result.title)
            st.write("**Release Year:**", final_result.release_year)
            st.write("**Rating:**", final_result.rating)

            st.write("**Genres:**")
            st.write(", ".join(final_result.genre))

            st.write("**Cast:**")
            for actor in final_result.cast:
                st.write(f"- {actor}")

            st.subheader("📝 Movie Summary")
            st.write(final_result.summary)

            # Display JSON Output
            with st.expander("View Structured JSON"):
                st.json(final_result.model_dump())

        except Exception as e:
            st.error(f"An error occurred: {e}")
