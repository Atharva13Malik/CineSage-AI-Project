
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel
from typing import List, Optional
from langchain_core.output_parsers import PydanticOutputParser
from langchain_mistralai import ChatMistralAI


load_dotenv()


# -----------------------------
# Pydantic Schema
# -----------------------------

class Movie(BaseModel):

    title: str
    release_year: Optional[int] = None
    genre: List[str]
    director: Optional[str] = None
    cast: List[str]
    rating: Optional[float] = None
    summary: Optional[str] = None


# -----------------------------
# Pydantic Output Parser
# -----------------------------

parser = PydanticOutputParser(
    pydantic_object=Movie
)


# -----------------------------
# Mistral Model
# -----------------------------

model = ChatMistralAI(
    model_name="mistral-small-latest",
    temperature=0.7,
)


# -----------------------------
# Prompt
# -----------------------------

prompt = ChatPromptTemplate.from_messages({
    ('system', """Extract the following information from the given paragraph:
    {format_instructions}
    """),

    ("human", "{text}")


})


# -----------------------------
# User Input
# -----------------------------

para = input(
    "Enter the paragraph to extract information from: "
)


# -----------------------------
# Create Final Prompt
# -----------------------------

final_prompt = prompt.invoke({
    "text": para,
    "format_instructions": parser.get_format_instructions()
})


# -----------------------------
# Model Response
# -----------------------------

response = model.invoke(final_prompt)


# -----------------------------
# Parse Model Output
# -----------------------------

movie = parser.parse(response.content)


# -----------------------------
# Print Structured Output
# -----------------------------

print("\nExtracted Movie Information:")
print(movie)

