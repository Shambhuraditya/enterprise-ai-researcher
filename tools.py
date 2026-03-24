import os
import logging
from dotenv import load_dotenv

# Modern LangChain imports (Avoids the old 'langchain.tools' error)
from langchain_community.tools.tavily_search import TavilySearchResults

# Import your custom local PDF tool
from pdf_tool import search_policy_docs

# Setup standard logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("ToolsManager")

load_dotenv()

def get_enterprise_tools():
    """
    Assembles and validates all tools available to the Agent.
    This function ensures API keys are present before activating external tools,
    preventing hard crashes in production.
    """
    active_tools = []

    # 1. The Internal Knowledge Tool (PDFs)
    # We always load this because it relies on your local ChromaDB, not web APIs.
    active_tools.append(search_policy_docs)
    
    # 2. The External Web Search Tool (Tavily)
    tavily_key = os.getenv("TAVILY_API_KEY")
    
    if not tavily_key:
        logger.warning("⚠️ TAVILY_API_KEY is missing in .env. Web search disabled.")
    else:
        try:
            # We configure the tool with a clear description so the LLM 
            # knows exactly when to use the Web vs. when to use the PDFs.
            web_search_tool = TavilySearchResults(
                max_results=3,
                description=(
                    "A live internet search engine. Use this ONLY when you need "
                    "to answer questions about current events, live market trends, "
                    "or real-world data that is NOT found in the internal insurance documents."
                )
            )
            active_tools.append(web_search_tool)
        except Exception as e:
            logger.error(f"❌ Failed to load Web Search Tool: {e}")

    logger.info(f"✅ Successfully loaded {len(active_tools)} tools for the Agent.")
    return active_tools

# 3. EXPORT THE TOOLS LIST
# This is the exact variable that agent.py looks for: `from tools import tools`
tools = get_enterprise_tools()