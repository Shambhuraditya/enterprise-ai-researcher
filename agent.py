import os
from typing import Annotated, TypedDict, Literal
from dotenv import load_dotenv

# LangGraph Core Components
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langgraph.checkpoint.memory import MemorySaver

# LangChain & Gemini Integration
from langchain_google_genai import ChatGoogleGenerativeAI
from tools import tools  # This imports your list [web_search, search_policy_docs]

load_dotenv()

# 1. DEFINE THE AGENT STATE
# This uses Type Annotations to track the conversation history ('messages')
class AgentState(TypedDict):
    messages: Annotated[list, add_messages]

# 2. THE RESEARCHER AGENT CLASS
class EnterpriseResearcher:
    def __init__(self):
        # Initialize the Brain (Gemini 1.5 Flash)
        # We bind the tools here so the LLM knows what 'powers' it has
        self.llm = ChatGoogleGenerativeAI(
            model="gemini-1.5-flash",
            temperature=0, # 0 = Factual/Deterministic for Enterprise use
            streaming=True
        ).bind_tools(tools)
        
        # Setup the Graph
        self.workflow = self._create_workflow()
        self.memory = MemorySaver()
        self.app = self.workflow.compile(checkpointer=self.memory)

    def _create_workflow(self):
        """Builds the internal logic 'Map' of the AI."""
        builder = StateGraph(AgentState)

        # Define Nodes (The 'Rooms' in the brain)
        builder.add_node("assistant", self._call_model)
        builder.add_node("action", ToolNode(tools))

        # Define Edges (The 'Paths' between rooms)
        builder.add_edge(START, "assistant")
        
        # This is the 'Decision Point'
        # If the LLM wants to use a tool, go to 'action'. Otherwise, go to 'END'.
        builder.add_conditional_edges(
            "assistant",
            self._should_continue,
        )
        
        # After taking an action, always go back to the assistant to summarize
        builder.add_edge("action", "assistant")
        
        return builder
# 1. Update the Literal to use the raw string "__end__"
    def _should_continue(self, state: AgentState) -> Literal["action", "__end__"]:
        """Logic to determine if the Agent needs to use a tool."""
        messages = state['messages']
        last_message = messages[-1]
        
        # If the AI decided it needs to search, go to the action node
        if last_message.tool_calls:
            return "action"
            
        # 2. Return the raw string instead of the END variable
        return "__end__"

    def _call_model(self, state: AgentState):
        """The core thinking process of the LLM."""
        response = self.llm.invoke(state['messages'])
        return {"messages": [response]}

# 3. INITIALIZE THE GLOBAL GRAPH INSTANCE
# This is what main.py will import
researcher_agent = EnterpriseResearcher()
graph = researcher_agent.app