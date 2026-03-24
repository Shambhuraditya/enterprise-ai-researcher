import os
import logging
from dotenv import load_dotenv

# 1. Load Keys First
load_dotenv()

# Modern Imports
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_tavily import TavilySearch
from langchain_core.tools import tool
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from typing import Annotated, TypedDict

# Setup Logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("EnterpriseResearcher")

# --- PDF DATA HANDLING ---
def get_retriever():
    if not os.path.exists("./data") or not os.listdir("./data"):
        logger.warning("No PDFs found in ./data folder.")
        return None
    
    loader = PyPDFDirectoryLoader("./data")
    docs = loader.load()
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    splits = splitter.split_documents(docs)
    
    return Chroma.from_documents(
        documents=splits, 
        embedding=GoogleGenerativeAIEmbeddings(model="models/embedding-001")
    ).as_retriever()

# --- THE TOOLS ---
@tool
def search_internal_docs(query: str):
    """Use this to search the internal insurance policy PDFs for facts."""
    retriever = get_retriever()
    if not retriever: return "No internal documents available to search."
    docs = retriever.get_relevant_documents(query)
    return "\n\n".join([d.page_content for d in docs])

web_tool = TavilySearch(max_results=3)
tools = [web_tool, search_internal_docs]

# --- THE AGENT GRAPH ---
class State(TypedDict):
    messages: Annotated[list, add_messages]

model = ChatGoogleGenerativeAI(model="gemini-1.5-flash", temperature=0).bind_tools(tools)

def assistant(state: State):
    return {"messages": [model.invoke(state["messages"])]}

workflow = StateGraph(State)
workflow.add_node("agent", assistant)
workflow.add_node("tools", ToolNode(tools))
workflow.add_edge(START, "agent")
workflow.add_conditional_edges("agent", tools_condition)
workflow.add_edge("tools", "agent")

app = workflow.compile()