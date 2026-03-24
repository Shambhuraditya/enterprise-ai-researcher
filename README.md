# 💼 Enterprise AI Researcher (Agentic RAG)

An intelligent, context-aware AI agent built to analyze complex internal insurance documents and perform live internet research. This project demonstrates an enterprise-grade Retrieval-Augmented Generation (RAG) architecture using LangGraph for agentic routing and Streamlit for a user-friendly frontend.

**Developer:** Shambhuraditya Pawar

---

## 🌟 Key Features

* **Agentic Routing:** Uses LangGraph to dynamically decide whether to search internal databases or browse the live web based on the user's prompt.
* **Local Document Processing:** Ingests internal company PDFs (like insurance manuals) and securely stores them in a local ChromaDB vector database.
* **Live Market Research:** Integrates Tavily Search API to answer queries about real-world events, 2026 market trends, or external data not found in local documents.
* **Graceful Degradation:** Built with robust error handling. If APIs fail or databases are empty, the agent continues to function using available tools without crashing.
* **Interactive Web UI:** Features a sleek, responsive Streamlit dashboard with session state management for ongoing chat history.

---

## 🏗️ System Architecture

* **LLM Engine:** Google Gemini 1.5 Flash
* **Orchestration:** LangChain & LangGraph
* **Vector Store:** ChromaDB (Local)
* **Embeddings:** Google Generative AI Embeddings
* **Web Search Tool:** Tavily Search API
* **Frontend UI:** Streamlit

*(Optional: Insert a screenshot of your Streamlit dashboard here by adding `![App Screenshot](link-to-image)`)*

---

## 🚀 Installation & Setup

Follow these steps to run the Enterprise AI Researcher on your local machine.

### 1. Clone the Repository
```bash
git clone [https://github.com/Shambhuraditya/enterprise-rag-agent.git](https://github.com/Shambhuraditya/enterprise-rag-agent.git)
cd enterprise-rag-agent






python3 -m venv venv
source venv/bin/activate  # On Windows use: venv\Scripts\activate



pip install -r requirements.txt

python3 -m streamlit run app.py
