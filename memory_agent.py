# memory_agent.py (LangGraph Platform compatible entry point)
import os
import json
from typing import Dict, Any
from langgraph.graph import StateGraph, END
from agent import AgentConfig, MemoryAgent, AgentState

def create_memory_agent_graph(config: Dict[str, Any] = None):
    """
    Entry point for LangGraph Platform deployment
    
    Args:
        config: Configuration dictionary from LangGraph Platform
    """
    if config is None:
        config = {}
    
    # Extract configuration with defaults
    agent_config = AgentConfig(
        agent_id=config.get("agent_id", os.getenv("AGENT_ID", "langgraph_memory_agent")),
        db_path=config.get("db_path", os.getenv("DB_PATH", "./agent_memory.db")),
        llm_model=config.get("llm_model", os.getenv("LLM_MODEL", "gpt-4o-mini")),
        remote_agents=config.get("remote_agents", json.loads(os.getenv("REMOTE_AGENTS", "{}")))
    )
    
    # Create the memory agent
    memory_agent = MemoryAgent(agent_config)
    
    # Return the compiled graph for LangGraph Platform
    return memory_agent.graph

# For backwards compatibility and direct imports
def get_graph():
    """Alternative entry point"""
    return create_memory_agent_graph()

# Export for LangGraph Platform auto-discovery
__all__ = ["create_memory_agent_graph", "get_graph"]