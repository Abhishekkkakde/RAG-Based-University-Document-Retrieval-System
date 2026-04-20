import os
from typing import List
from dotenv import load_dotenv
from pydantic import BaseModel, Field

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate

load_dotenv()

# Define structure for the LLM output using Pydantic
class RAGResponse(BaseModel):
    answer: str = Field(description="The detailed answer to the user's query based on the context.")
    related_questions: List[str] = Field(description="2 to 3 related follow-up questions based on the query and context.")

def load_faiss_index(index_path="faiss_index"):
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    if not os.path.exists(index_path):
        return None
    # allow_dangerous_deserialization is needed in newer versions of FAISS/Langchain to load local files safely
    return FAISS.load_local(index_path, embeddings, allow_dangerous_deserialization=True)

def process_query(query: str, vectorstore, compare_mode: bool = False) -> tuple[str, List[str]]:
    if not vectorstore:
        return "FAISS index not found. Please run indexing.py first.", []
    
    # In comparison mode, retrieve more documents to ensure data for multiple targets is fetched
    k = 4 if compare_mode else 2
    docs = vectorstore.similarity_search(query, k=k)
    context = "\n\n---\n\n".join([d.page_content for d in docs])
    
    # Initialize Google Gemini using the conversational agent
    # Gemini 2.5 Flash provides fast responses
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.1)
    
    # Enforce structured output to get answers + related questions simultaneously
    structured_llm = llm.with_structured_output(RAGResponse)
    
    system_prompt = """You are a smart university counseling assistant. 
Use the following context to answer the user's query.

INSTRUCTIONS:
1. If the user query is a simple question, provide a concise but factual answer.
2. If the user query asks to COMPARE two or more universities, structure your response to highlight the differences (e.g., Fees, Placements, Location). Use markdown tables or bullet points for readability.
3. If the information is not in the context, clearly state that you do not have the information. Do not guess or hallucinate.
4. Provide your answer focusing only on the universities mentioned in the context.

Context:
{context}

Query: {query}
"""
    prompt = PromptTemplate.from_template(system_prompt)
    chain = prompt | structured_llm
    
    try:
        result = chain.invoke({"context": context, "query": query})
        return result.answer, result.related_questions
    except Exception as e:
        return f"Error communicating with LLM: {str(e)}", []
