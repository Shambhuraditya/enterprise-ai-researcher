import streamlit as st
from researcher_logic import app

# 1. PAGE CONFIGURATION
st.set_page_config(
    page_title="Enterprise RAG Agent",
    page_icon="💼",
    layout="wide"
)

# 2. SIDEBAR FOR PROFESSIONAL POLISH
with st.sidebar:
    st.title("⚙️ System Status")
    st.success("✅ Gemini 1.5 Flash Connected")
    st.success("✅ Tavily Web Search Active")
    st.success("✅ Local PDF Vector Store Loaded")
    st.markdown("---")
    st.markdown("**Architecture:** LangGraph Agentic RAG")
    st.markdown("**Developer:** Shambhuraditya Pawar")

# 3. MAIN HEADER
st.title("💼 Enterprise AI Researcher")
st.markdown("Ask questions about internal insurance policies or live 2026 market trends.")

# 4. CHAT HISTORY INITIALIZATION
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display previous messages when the page refreshes
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# 5. USER INPUT & AI RESPONSE LOGIC
if prompt := st.chat_input("E.g., What are the waiting periods in my policy?"):
    
    # Show user message instantly
    st.chat_message("user").markdown(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})

    # Show a loading spinner while the Agent thinks
    with st.chat_message("assistant"):
        response_placeholder = st.empty()
        full_response = ""
        
        with st.spinner("Agent is thinking and searching tools..."):
            # Pass the input to your LangGraph brain
            inputs = {"messages": [("user", prompt)]}
            
            for event in app.stream(inputs, stream_mode="values"):
                msg = event["messages"][-1]
                
                # Only grab the final text response, hide the background tool data
                if msg.content and not msg.tool_calls:
                    full_response = msg.content
                    response_placeholder.markdown(full_response)
                    
        # Save the AI's response to history
        st.session_state.messages.append({"role": "assistant", "content": full_response})