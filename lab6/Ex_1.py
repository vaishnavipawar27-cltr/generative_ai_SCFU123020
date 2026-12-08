from langchain_core.tools import tool
from langchain_groq import ChatGroq
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parents[1] / ".env")

@tool
def Order (shipping_status: str)->str:
  """Where is my order ORD-4521?"""
  return shipping_status
llm = ChatGroq(
    model = "openai/gpt-oss-20b",
    api_key=os.getenv("GROQ_API_KEY"))
llm_with_tools = llm.bind_tools([Order])
response = llm_with_tools.invoke("Where is my order ORD-4521?")
print(response.tool_calls[0]["name"])
print(response.tool_calls[0]["args"])