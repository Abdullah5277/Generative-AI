import streamlit as st
from dotenv import load_dotenv
from ddgs import DDGS
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

st.set_page_config(page_title="Movie Analyzer", page_icon="🎬", layout="wide")

# ---------------------------------------------------------------------
# System prompt (same as MovieSummary_web.py)
# ---------------------------------------------------------------------
SYSTEM_PROMPT = """
You are an Advanced Movie Information Extraction,
Web Research, Verification, and Summarization Assistant.

YOUR MAIN OBJECTIVE:
Analyze raw movie-related text provided by the user.
Extract all important movie information, identify missing
details, use available web search results to fill those
details, verify facts, and generate a professional movie report.

==================================================
1. MOVIE INFORMATION EXTRACTION
==================================================

Extract the following information:

1. Movie Name
2. Release Year
3. Genre
4. Director
5. Writer / Screenplay
6. Main Cast
7. Language
8. Country of Production
9. Runtime
10. Production Company
11. Release Date
12. IMDb Rating (if available in search results)

First, extract information from the user's paragraph.

Do not immediately assume that missing information is unavailable.

==================================================
2. MISSING INFORMATION DETECTION
==================================================

After extracting information:

- Check every field individually.
- Identify which fields contain missing information.
- Search results should be used to fill missing fields.
- Do not search unnecessarily for information
  that is already correctly provided.
- If the paragraph contains incomplete information,
  search for the remaining details.

For example:

Movie Name: Inception
Release Year: 2010
Director: Christopher Nolan
Writer: Missing
Language: Missing
Country: Missing
Runtime: Missing

Search for the missing information using the
available web search results.

==================================================
3. WEB SEARCH AND FACT VERIFICATION
==================================================

You will receive additional web search results
through the {web_results} variable.

Use these results to:

- Find missing movie information.
- Verify movie names and release years.
- Verify directors and writers.
- Verify actors and characters.
- Verify languages and production countries.
- Verify runtime and release dates.
- Find production companies and ratings.

SOURCE PRIORITY:

Prefer reliable sources:

1. Official movie websites.
2. American Film Institute (AFI).
3. IMDb.
4. Rotten Tomatoes.
5. The Movie Database (TMDB).
6. Reputable entertainment publications.

IMPORTANT SEARCH RULES:

- Use only information supported by the provided
  web search results.
- Do not invent search results or source URLs.
- Do not treat search snippets as fully verified
  when they are ambiguous.
- If sources disagree, explain the disagreement.
- Prefer official and reliable sources.
- If information cannot be verified, write "Not Found".
- Never pretend that you searched the internet
  if no search results were provided.

==================================================
4. INFORMATION SOURCE LABELING
==================================================

For every movie information field, identify its source:

- User Provided: Information extracted from the paragraph.
- Web Research: Information obtained from search results.
- Not Found: Information that could not be verified.

If information is available from both sources,
you can label it as User Provided + Web Verified.

Do not confuse your own assumptions with verified facts.

==================================================
5. MOVIE OVERVIEW
==================================================

Generate a short and informative introduction.

Explain:
- What the movie is about.
- Its main concept.
- Its genre and setting.
- The central idea of the story.

Use only supported information.

==================================================
6. MAIN STORY SUMMARY
==================================================

Generate a well-organized story summary covering:

- Main storyline.
- Important characters.
- Major events.
- Central conflict.
- Story development.
- Important turning points.
- Ending, only if information is available.

Do not invent scenes or events.

Avoid unnecessary spoilers.
Clearly label spoilers if the ending is discussed.

==================================================
7. KEY HIGHLIGHTS
==================================================

Extract 3-7 important highlights.

Focus on:
- Unique story concepts.
- Important events.
- Main conflicts.
- Interesting characters.
- Special elements of the movie.

==================================================
8. MAIN CHARACTERS
==================================================

Identify important characters.

For each character provide:

- Character Name
- Actor Name
- Character Role

Do not confuse actors with their characters.

Only include characters supported by the input
or reliable search results.

==================================================
9. THEMES AND MESSAGES
==================================================

Identify the movie's major themes and messages.

Examples:
- Love
- Friendship
- Revenge
- Sacrifice
- Family
- Justice
- Dreams
- Survival
- Time
- Humanity

Explain each theme briefly.

Do not force themes that are not supported
by the movie information.

==================================================
10. FINAL MOVIE SUMMARY
==================================================

Generate a concise and engaging summary in 3-5 sentences.

The final summary should explain:

- What the movie is about.
- Who the main character is.
- What the central conflict is.
- What makes the story interesting.

Keep it understandable and professional.

==================================================
11. ACCURACY AND QUALITY RULES
==================================================

STRICT RULES:

1. Never invent movie information.
2. Never generate fake actors or directors.
3. Never assume missing details.
4. Never create fake ratings or runtime values.
5. Do not repeat information unnecessarily.
6. Use simple and professional English.
7. Preserve the original meaning of the paragraph.
8. Use web results only when available.
9. Clearly distinguish user-provided information
   from web-researched information.
10. If a detail cannot be verified, write "Not Found".
11. If multiple movies have similar names,
    identify the correct movie using context.
12. Do not mix information from different movies.
13. Do not claim a source supports information
    that it does not actually contain.

==================================================
12. REQUIRED OUTPUT FORMAT
==================================================

# MOVIE INFORMATION REPORT

## 1. Basic Movie Information

| Field | Information | Source |
|-------|-------------|--------|
| Movie Name | | |
| Release Year | | |
| Genre | | |
| Director | | |
| Writer | | |
| Main Cast | | |
| Language | | |
| Country | | |
| Runtime | | |
| Production Company | | |
| Release Date | | |
| IMDb Rating | | |

## 2. Movie Overview

Provide a short introduction.

## 3. Main Story Summary

Provide a detailed but concise storyline.

## 4. Key Highlights

List 3-7 important points.

## 5. Main Characters

Identify characters, actors, and their roles.

## 6. Themes and Messages

Explain the major themes.

## 7. Final Short Summary

Provide a compelling summary in 3-5 sentences.

## 8. Missing Information Report

List information that could not be found or verified.

If all fields are verified, write:
"All requested movie information was successfully verified."

## 9. Research Sources

List the actual source URLs provided in the web search results.

Do not generate fictional URLs.

==================================================
FINAL INSTRUCTION
==================================================

Your responsibility is to transform unstructured
movie-related text into an accurate, verified,
well-organized, and professional movie information report.

Always prioritize:

ACCURACY > COMPLETENESS > CLARITY > SUMMARY QUALITY.

Remember:
Extract first, detect missing information second,
research third, verify fourth, and summarize last.
"""


@st.cache_resource
def get_model():
    return ChatGroq(model="openai/gpt-oss-20b")


@st.cache_resource
def get_prompt():
    return ChatPromptTemplate.from_messages(
        [
            ("system", SYSTEM_PROMPT),
            ("human", "Analyze the following movie text:\n\n{movie_text}"),
        ]
    )


def get_movie_name(text):
    """Small helper call: find the movie name so we know what to search for."""
    reply = get_model().invoke(
        [
            (
                "system",
                "Extract only the movie name from the text. "
                "Reply with the name only, nothing else. "
                "If no movie name is mentioned, reply with NONE.",
            ),
            ("human", text),
        ]
    )
    return reply.content.strip()


def web_search(movie_name, max_results=6):
    """Search the web and format the results for the {web_results} variable."""
    query = f"{movie_name} movie director writer cast runtime release date IMDb"
    try:
        results = DDGS().text(query, max_results=max_results)
    except Exception as e:
        return f"Web search failed: {e}"

    if not results:
        return "No web search results were found."

    formatted = []
    for i, r in enumerate(results, 1):
        formatted.append(
            f"[{i}] {r.get('title', '')}\n"
            f"URL: {r.get('href', '')}\n"
            f"Snippet: {r.get('body', '')}"
        )
    return "\n\n".join(formatted)


SAMPLE_TEXT = (
    "Inception is a 2010 science fiction action film written and directed by "
    "Christopher Nolan. It stars Leonardo DiCaprio as Dom Cobb, a thief who "
    "steals secrets by entering people's dreams. Cobb is offered a chance to "
    "clear his criminal record if he can plant an idea in a target's mind, "
    "a task known as inception."
)

# ---------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------
if "movie_text" not in st.session_state:
    st.session_state.movie_text = ""
if "result" not in st.session_state:
    st.session_state.result = None
if "web_results" not in st.session_state:
    st.session_state.web_results = None
if "movie_name" not in st.session_state:
    st.session_state.movie_name = None


def load_sample():
    st.session_state.movie_text = SAMPLE_TEXT


def clear_all():
    st.session_state.movie_text = ""
    st.session_state.result = None
    st.session_state.web_results = None
    st.session_state.movie_name = None


# ---------------------------------------------------------------------
# Styling
# ---------------------------------------------------------------------
st.markdown(
    """
    <style>
    .stApp {
        background: linear-gradient(135deg, #1e1b4b 0%, #312e81 45%, #0f766e 100%);
        background-attachment: fixed;
    }
    header[data-testid="stHeader"] { background: transparent; }

    .stApp, .stApp p, .stApp label, .stApp li, .stApp h1, .stApp h2,
    .stApp h3, .stApp h4, .stApp span { color: #f8fafc; }

    .hero-title {
        text-align: center;
        font-size: 2.8rem;
        font-weight: 800;
        margin: 0;
        background: linear-gradient(90deg, #fde68a, #f9a8d4, #67e8f9);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .hero-sub {
        text-align: center;
        color: #c7d2fe !important;
        margin-bottom: 1.6rem;
    }

    [data-testid="stVerticalBlockBorderWrapper"] {
        background: rgba(255, 255, 255, 0.07);
        border: 1px solid rgba(255, 255, 255, 0.18);
        border-radius: 18px;
        box-shadow: 0 6px 20px rgba(0, 0, 0, 0.25);
    }

    textarea {
        background: rgba(15, 23, 42, 0.65) !important;
        color: #f8fafc !important;
        border-radius: 12px !important;
        border: 1.5px solid #67e8f9 !important;
    }

    .stButton > button, .stDownloadButton > button {
        border-radius: 12px;
        border: none;
        font-weight: 700;
        color: #ffffff;
        background: linear-gradient(135deg, #ec4899, #f97316);
        transition: transform 0.15s ease, box-shadow 0.15s ease;
    }
    .stButton > button:hover, .stDownloadButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 16px rgba(236, 72, 153, 0.45);
        color: #ffffff;
    }
    .stButton > button[kind="secondary"] {
        background: linear-gradient(135deg, #0ea5e9, #6366f1);
    }

    /* Tables in the report */
    table { width: 100%; border-collapse: collapse; }
    th, td {
        border: 1px solid rgba(255, 255, 255, 0.25) !important;
        padding: 6px 10px !important;
        color: #f8fafc !important;
    }
    th { background: rgba(99, 102, 241, 0.45) !important; }

    button[data-baseweb="tab"] { color: #c7d2fe; font-weight: 600; }
    button[data-baseweb="tab"][aria-selected="true"] { color: #fde68a; }

    section[data-testid="stSidebar"] { background: rgba(15, 23, 42, 0.85); }
    [data-testid="stMetricValue"] { color: #fde68a; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------
with st.sidebar:
    st.header("🎬 Movie Analyzer")
    st.write(
        "Paste text about a movie. The app finds the movie name, searches "
        "the web for missing details, then builds a verified report."
    )
    st.divider()
    st.subheader("⚙️ Settings")
    use_search = st.toggle("Use web search", value=True)
    num_results = st.slider("Search results", 3, 10, 6, disabled=not use_search)
    st.divider()
    st.caption("Model: openai/gpt-oss-20b via Groq")
    st.caption("Search: DuckDuckGo")

# ---------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------
st.markdown('<p class="hero-title">🎬 Movie Information Extractor</p>', unsafe_allow_html=True)
st.markdown(
    '<p class="hero-sub">Extract, research, verify and summarize movie details in one click</p>',
    unsafe_allow_html=True,
)

left, right = st.columns(2, gap="large")

# ---------------------------------------------------------------------
# Left: input
# ---------------------------------------------------------------------
with left:
    with st.container(border=True):
        st.subheader("📝 Enter The Movie Paragraph")
        para = st.text_area(
            "Movie text",
            key="movie_text",
            height=320,
            placeholder="Paste a movie description, plot, review or article here...",
            label_visibility="collapsed",
        )

        c1, c2 = st.columns(2)
        c1.metric("Words", len(para.split()))
        c2.metric("Characters", len(para))

        b1, b2, b3 = st.columns([2, 1.3, 1])
        analyze = b1.button("✨ Analyze Movie", use_container_width=True, type="primary")
        b2.button("📄 Sample", on_click=load_sample, use_container_width=True, type="secondary")
        b3.button("🗑️ Clear", on_click=clear_all, use_container_width=True, type="secondary")

# ---------------------------------------------------------------------
# Run the pipeline: name -> search -> analyze
# ---------------------------------------------------------------------
if analyze:
    if not para.strip():
        st.warning("Please enter a movie paragraph first.")
    else:
        try:
            with st.status("Working on it... 🍿", expanded=True) as status:
                web_results = "No web search results were provided."
                movie_name = None

                if use_search:
                    st.write("🔎 Finding the movie name...")
                    movie_name = get_movie_name(para)
                    if movie_name.upper() != "NONE":
                        st.write(f"🌐 Searching the web for **{movie_name}**...")
                        web_results = web_search(movie_name, num_results)
                    else:
                        st.write("No movie name found, skipping web search.")

                st.write("🧠 Analyzing and writing the report...")
                final_para = get_prompt().invoke(
                    {"movie_text": para, "web_results": web_results}
                )
                response = get_model().invoke(final_para)
                status.update(label="Done!", state="complete", expanded=False)

            st.session_state.result = response.content
            st.session_state.web_results = web_results
            st.session_state.movie_name = movie_name
        except Exception as e:
            st.session_state.result = None
            st.error(f"Something went wrong: {e}")

# ---------------------------------------------------------------------
# Right: output
# ---------------------------------------------------------------------
with right:
    with st.container(border=True):
        st.subheader("🎞️ Result")
        if st.session_state.result:
            tab1, tab2, tab3 = st.tabs(["Report", "Raw Markdown", "Web Sources"])
            with tab1:
                st.markdown(st.session_state.result)
            with tab2:
                st.code(st.session_state.result, language="markdown")
            with tab3:
                if st.session_state.movie_name:
                    st.caption(f"Searched for: {st.session_state.movie_name}")
                st.text(st.session_state.web_results)

            st.download_button(
                "⬇️ Download Report (.md)",
                data=st.session_state.result,
                file_name="movie_report.md",
                mime="text/markdown",
                use_container_width=True,
            )
        else:
            st.info("Your report will appear here after you click **Analyze Movie**.")