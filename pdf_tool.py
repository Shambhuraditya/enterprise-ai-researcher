import os
import logging
from dotenv import load_dotenv

# Modern LangChain Core Imports
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.tools import tool

# 1. SETUP LOGGING & ENVIRONMENT
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("PDF_Tool")

load_dotenv()

# 2. SYSTEM CONSTANTS
DATA_DIR = "./data"
DB_DIR = "./enterprise_db"

# 3. VECTOR DATABASE INITIALIZATION
def _initialize_vector_db():
    """Safely loads PDFs and creates the persistent Chroma database."""
    # Ensure the data directory exists
    if not os.path.exists(DATA_DIR):
        os.makedirs(DATA_DIR)
        logger.warning(f"Created '{DATA_DIR}' folder. Please add PDF policies.")
        return None

    # Check if the folder is empty
    if not os.listdir(DATA_DIR):
        logger.warning(f"'{DATA_DIR}' is empty. PDF search tool will be bypassed.")
        return None

    try:
        # Prevent Google API validation errors by checking the key first
        if not os.getenv("GOOGLE_API_KEY"):
            logger.error("GOOGLE_API_KEY missing. Cannot create embeddings.")
            return None

        # Set up the embedding model
        embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")
        
        # Load and Split the PDFs
        loader = PyPDFDirectoryLoader(DATA_DIR)
        docs = loader.load()
        
        if not docs:
            logger.warning("No readable text found in the provided PDFs.")
            return None

        # Overlap helps keep insurance clauses from being cut in half
        splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
        chunks = splitter.split_documents(docs)
        
        # Create and persist the database
        logger.info(f"Indexing {len(chunks)} chunks into local ChromaDB...")
        vectorstore = Chroma.from_documents(
            documents=chunks,
            embedding=embeddings,
            persist_directory=DB_DIR
        )
        return vectorstore
        
    except Exception as e:
        logger.error(f"Failed to initialize Vector DB: {e}")
        return None

# Build the database instantly when this file is imported
vector_db = _initialize_vector_db()

# 4. THE EXPORTED AGENT TOOL
@tool
def search_policy_docs(query: str) -> str:
    """
    Searches internal company PDF documents, policy rules, and insurance manuals.
    Use this tool FIRST when the user asks about their specific policy, limits, or coverage.
    """
    if vector_db is None:
        return (
            "System Error: Internal document database is currently empty or offline. "
            "Please advise the user to check the ./data folder."
        )
    
    try:
        # Retrieve the top 3 most relevant sections from the PDFs
        docs = vector_db.similarity_search(query, k=3)
        
        if not docs:
            return "No relevant information found in the internal documents for this query."
        
        # Format the output cleanly so the LLM can read it easily
        formatted_results = "\n\n---\n\n".join([doc.page_content for doc in docs])
        return f"INTERNAL DOCUMENT RESULTS:\n\n{formatted_results}"
        
    except Exception as e:
        return f"Error while searching internal documents: {str(e)}"