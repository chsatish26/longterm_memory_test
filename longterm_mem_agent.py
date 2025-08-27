#!/usr/bin/env python3
"""
Fixed LangGraph Memory Agent - Resolves tool call issues
"""

# Load environment variables from .env file if available
def load_env_file():
    """Load environment variables from .env file"""
    import os
    from pathlib import Path
    env_file_path = os.path.join(os.path.dirname(__file__), '.env')
    if os.path.exists(env_file_path):
        with open(env_file_path, 'r') as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith('#') and '=' in line:
                    key, value = line.split('=', 1)
                    key = key.strip()
                    value = value.strip().strip('"').strip("'")
                    os.environ[key] = value

# Try to load environment variables first
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    load_env_file()

import asyncio
import sqlite3
import json
import uuid
from datetime import datetime, timezone
from typing import Dict, Any, List, Optional, TypedDict, Annotated
from dataclasses import dataclass
import httpx
import os
from pathlib import Path
import langsmith_tracer

# LangGraph imports with fallbacks
try:
    from langgraph.graph import StateGraph, END
    from langgraph.graph import START
except ImportError:
    from langgraph.graph import StateGraph, END
    START = "__start__"

from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, ToolMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI

try:
    from langgraph.graph.message import add_messages
except ImportError:
    def add_messages(left, right):
        if isinstance(right, list):
            return left + right
        return left + [right]

# Configuration
@dataclass
class AgentConfig:
    agent_id: str
    db_path: str = "agent_memory.db"
    llm_model: str = "gpt-4o-mini"
    remote_agents: Dict[str, str] = None
    
    def __post_init__(self):
        if self.remote_agents is None:
            self.remote_agents = {}

# State definition
class AgentState(TypedDict):
    messages: Annotated[List[BaseMessage], add_messages]
    memory_context: Dict[str, Any]
    agent_id: str
    conversation_id: str
    remote_responses: Dict[str, Any]

# Simplified Memory Manager
class LongTermMemory:
    def __init__(self, db_path: str, agent_id: str):
        self.db_path = db_path
        self.agent_id = agent_id
        self.init_database()
    
    def init_database(self):
        """Initialize SQLite database with memory tables"""
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS conversations (
                    id TEXT PRIMARY KEY,
                    agent_id TEXT NOT NULL,
                    user_id TEXT,
                    title TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    metadata TEXT
                )
            """)
            
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS memory_entries (
                    id TEXT PRIMARY KEY,
                    agent_id TEXT NOT NULL,
                    conversation_id TEXT,
                    entry_type TEXT NOT NULL,
                    content TEXT NOT NULL,
                    importance_score REAL DEFAULT 0.5,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    accessed_count INTEGER DEFAULT 0,
                    last_accessed TIMESTAMP,
                    tags TEXT,
                    FOREIGN KEY (conversation_id) REFERENCES conversations (id)
                )
            """)
            
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS agent_interactions (
                    id TEXT PRIMARY KEY,
                    source_agent_id TEXT NOT NULL,
                    target_agent_id TEXT NOT NULL,
                    interaction_type TEXT NOT NULL,
                    content TEXT NOT NULL,
                    response TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    status TEXT DEFAULT 'pending'
                )
            """)
            
            conn.commit()
    
    def store_memory(self, content: str, entry_type: str = "general", 
                    conversation_id: str = None, tags: List[str] = None,
                    importance_score: float = 0.5) -> str:
        memory_id = str(uuid.uuid4())
        
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO memory_entries 
                (id, agent_id, conversation_id, entry_type, content, importance_score, tags)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            """, (memory_id, self.agent_id, conversation_id, entry_type, 
                  content, importance_score, json.dumps(tags or [])))
            conn.commit()
        
        return memory_id
    
    def retrieve_memories(self, query: str = None, entry_type: str = None,
                         conversation_id: str = None, limit: int = 10) -> List[Dict]:
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            
            sql = """
                SELECT id, content, entry_type, importance_score, created_at, 
                       accessed_count, tags
                FROM memory_entries 
                WHERE agent_id = ?
            """
            params = [self.agent_id]
            
            if entry_type:
                sql += " AND entry_type = ?"
                params.append(entry_type)
            
            if conversation_id:
                sql += " AND conversation_id = ?"
                params.append(conversation_id)
            
            if query:
                sql += " AND content LIKE ?"
                params.append(f"%{query}%")
            
            sql += " ORDER BY importance_score DESC, created_at DESC LIMIT ?"
            params.append(limit)
            
            cursor.execute(sql, params)
            results = cursor.fetchall()
            
            # Update access counts
            memory_ids = [r[0] for r in results]
            if memory_ids:
                placeholders = ','.join('?' * len(memory_ids))
                cursor.execute(f"""
                    UPDATE memory_entries 
                    SET accessed_count = accessed_count + 1, 
                        last_accessed = CURRENT_TIMESTAMP
                    WHERE id IN ({placeholders})
                """, memory_ids)
                conn.commit()
            
            return [
                {
                    'id': r[0], 'content': r[1], 'entry_type': r[2],
                    'importance_score': r[3], 'created_at': r[4],
                    'accessed_count': r[5], 'tags': json.loads(r[6] or '[]')
                }
                for r in results
            ]
    
    def store_conversation(self, conversation_id: str, user_id: str = None, 
                          title: str = None, metadata: Dict = None) -> str:
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT OR REPLACE INTO conversations 
                (id, agent_id, user_id, title, metadata, updated_at)
                VALUES (?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
            """, (conversation_id, self.agent_id, user_id, title, 
                  json.dumps(metadata or {})))
            conn.commit()
        return conversation_id

# Simplified Agent Class
class MemoryAgent:
    def __init__(self, config: AgentConfig):
        self.config = config
        self.memory = LongTermMemory(config.db_path, config.agent_id)
        self.llm = ChatOpenAI(model=config.llm_model, temperature=0.1)
        self.graph = self._create_graph()
    
    def _create_graph(self):
        """Create a simplified graph that handles tool calls properly"""
        
        def should_use_tools(state: AgentState) -> str:
            """Determine if we should use tools based on the user message"""
            if not state["messages"]:
                return "respond"
                
            last_human_message = None
            for msg in reversed(state["messages"]):
                if isinstance(msg, HumanMessage):
                    last_human_message = msg.content.lower()
                    break
            
            if not last_human_message:
                return "respond"
            
            # Keywords that suggest tool usage
            store_keywords = ["remember", "store", "save", "keep track", "note that"]
            retrieve_keywords = ["recall", "what do you remember", "what do you know", "tell me about", "search"]
            
            if any(keyword in last_human_message for keyword in store_keywords):
                return "store_memory"
            elif any(keyword in last_human_message for keyword in retrieve_keywords):
                return "retrieve_memory"
            else:
                return "respond"
        
        def store_memory_node(state: AgentState):
            """Store memory based on user message"""
            try:
                last_human_message = None
                for msg in reversed(state["messages"]):
                    if isinstance(msg, HumanMessage):
                        last_human_message = msg.content
                        break
                
                if last_human_message:
                    # Extract information to store
                    content = last_human_message
                    
                    # Simple importance scoring
                    importance = 0.5
                    if any(word in last_human_message.lower() for word in ["important", "critical", "urgent", "deadline"]):
                        importance = 0.8
                    elif any(word in last_human_message.lower() for word in ["project", "work", "job"]):
                        importance = 0.7
                    
                    # Store the memory
                    memory_id = self.memory.store_memory(
                        content=content,
                        entry_type="user_info",
                        conversation_id=state.get("conversation_id"),
                        importance_score=importance
                    )
                    
                    response = AIMessage(
                        content=f"I've stored that information for future reference. I'll remember: {content[:100]}{'...' if len(content) > 100 else ''}"
                    )
                else:
                    response = AIMessage(content="I didn't find any information to store.")
                
                return {"messages": [response]}
                
            except Exception as e:
                response = AIMessage(content=f"I had trouble storing that information: {str(e)}")
                return {"messages": [response]}
        
        def retrieve_memory_node(state: AgentState):
            """Retrieve relevant memories"""
            try:
                last_human_message = None
                for msg in reversed(state["messages"]):
                    if isinstance(msg, HumanMessage):
                        last_human_message = msg.content
                        break
                
                if last_human_message:
                    # Search memories
                    memories = self.memory.retrieve_memories(
                        query=last_human_message,
                        limit=5
                    )
                    
                    if memories:
                        memory_text = "Here's what I remember:\n\n"
                        for i, memory in enumerate(memories, 1):
                            memory_text += f"{i}. {memory['content'][:150]}{'...' if len(memory['content']) > 150 else ''}\n"
                            memory_text += f"   (Stored: {memory['created_at']}, Type: {memory['entry_type']})\n\n"
                        
                        response = AIMessage(content=memory_text)
                    else:
                        response = AIMessage(content="I don't have any stored memories that match your request.")
                else:
                    response = AIMessage(content="What would you like me to recall?")
                
                return {"messages": [response]}
                
            except Exception as e:
                response = AIMessage(content=f"I had trouble retrieving memories: {str(e)}")
                return {"messages": [response]}
        
        def respond_node(state: AgentState):
            """Generate a regular response"""
            try:
                # Get some relevant context
                if state["messages"]:
                    last_human_message = None
                    for msg in reversed(state["messages"]):
                        if isinstance(msg, HumanMessage):
                            last_human_message = msg.content
                            break
                    
                    if last_human_message:
                        # Get relevant memories for context
                        memories = self.memory.retrieve_memories(
                            query=last_human_message,
                            limit=3
                        )
                        
                        if memories:
                            context = "Based on what I remember about you:\n"
                            for memory in memories:
                                context += f"- {memory['content'][:100]}{'...' if len(memory['content']) > 100 else ''}\n"
                            context += f"\nNow, regarding your question: {last_human_message}\n"
                            
                            # Create a conversation with context
                            messages_with_context = [
                                AIMessage(content=context),
                                HumanMessage(content=last_human_message)
                            ]
                            
                            response = self.llm.invoke(messages_with_context)
                        else:
                            # No relevant memories, respond normally
                            response = self.llm.invoke(state["messages"])
                    else:
                        response = self.llm.invoke(state["messages"])
                else:
                    response = AIMessage(content="Hello! How can I help you today?")
                
                return {"messages": [response]}
                
            except Exception as e:
                response = AIMessage(content=f"I encountered an error: {str(e)}. Please try again.")
                return {"messages": [response]}
        
        # Build the workflow
        workflow = StateGraph(AgentState)
        
        # Add nodes
        workflow.add_node("store_memory", store_memory_node)
        workflow.add_node("retrieve_memory", retrieve_memory_node)
        workflow.add_node("respond", respond_node)
        
        # Set entry point
        workflow.set_entry_point("respond")
        
        # Add conditional edges based on user intent
        workflow.add_conditional_edges(
            "respond",
            should_use_tools,
            {
                "store_memory": "store_memory",
                "retrieve_memory": "retrieve_memory", 
                "respond": END
            }
        )
        
        # End after tool usage
        workflow.add_edge("store_memory", END)
        workflow.add_edge("retrieve_memory", END)
        
        # Create checkpointer (simplified)
        try:
            from langgraph.checkpoint.memory import MemorySaver
            checkpointer = MemorySaver()
        except ImportError:
            checkpointer = None
        
        return workflow.compile(checkpointer=checkpointer)
    
    async def invoke(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """Invoke the agent with input data"""
        # Ensure required fields
        if "conversation_id" not in input_data:
            input_data["conversation_id"] = str(uuid.uuid4())
        
        if "agent_id" not in input_data:
            input_data["agent_id"] = self.config.agent_id
        
        if "memory_context" not in input_data:
            input_data["memory_context"] = {}
            
        if "remote_responses" not in input_data:
            input_data["remote_responses"] = {}
        
        # Store conversation metadata
        self.memory.store_conversation(
            input_data["conversation_id"],
            input_data.get("user_id"),
            input_data.get("title", f"Conversation {datetime.now().strftime('%Y-%m-%d %H:%M')}")
        )
        
        # Run the graph
        result = await self.graph.ainvoke(
            input_data,
            config={"configurable": {"thread_id": input_data["conversation_id"]}}
        )
        
        return result

# FastAPI app creation
def create_app(agent_config: AgentConfig):
    """Create FastAPI app for deployment"""
    try:
        from fastapi import FastAPI, HTTPException
        from pydantic import BaseModel
    except ImportError:
        raise ImportError("FastAPI and Pydantic required. Install with: pip install fastapi pydantic uvicorn")
    
    app = FastAPI(
        title=f"Memory Agent {agent_config.agent_id}",
        description="LangGraph Memory Agent with SQLite persistence",
        version="1.0.0"
    )
    agent = MemoryAgent(agent_config)
    
    class InvokeRequest(BaseModel):
        input: Dict[str, Any]
    
    @app.post("/invoke")
    async def invoke_agent(request: InvokeRequest):
        try:
            result = await agent.invoke(request.input)
            return result
        except Exception as e:
            print(f"Error in /invoke: {e}")
            raise HTTPException(status_code=500, detail=str(e))
    
    @app.get("/health")
    async def health_check():
        return {"status": "healthy", "agent_id": agent_config.agent_id}
    
    @app.get("/memories")
    async def get_memories(query: str = "", entry_type: str = "", limit: int = 10):
        try:
            memories = agent.memory.retrieve_memories(
                query=query if query else None,
                entry_type=entry_type if entry_type else None,
                limit=limit
            )
            return {"memories": memories}
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))
    
    return app

# Main execution
async def demo_main():
    """Demo the agent"""
    config = AgentConfig(
        agent_id="memory_agent_1",
        db_path="./data/agent_memory.db"
    )
    
    agent = MemoryAgent(config)
    
    # Test interaction
    test_input = {
        "messages": [HumanMessage(content="Hello! Please remember that I work on Python machine learning projects using TensorFlow and Scikit-learn.")],
        "conversation_id": "test_conversation_1",
        "user_id": "user_123",
        "agent_id": "memory_agent_1",
        "memory_context": {},
        "remote_responses": {}
    }
    
    print("Testing agent interaction...")
    result = await agent.invoke(test_input)
    print(f"Result: {result}")
    
    # Test memory retrieval
    test_recall = {
        "messages": [HumanMessage(content="What do you remember about my work?")],
        "conversation_id": "test_conversation_1",
        "user_id": "user_123"
    }
    
    print("\nTesting memory recall...")
    result2 = await agent.invoke(test_recall)
    print(f"Recall result: {result2}")

if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == "serve":
        # Run as web service
        try:
            import uvicorn
            
            config = AgentConfig(
                agent_id="memory_agent_1",
                db_path="./data/agent_memory.db"
            )
            
            app = create_app(config)
            print("🚀 Starting Fixed Memory Agent Web Server on http://localhost:8000")
            print("📖 API Documentation available at http://localhost:8000/docs")
            uvicorn.run(app, host="0.0.0.0", port=8000)
            
        except ImportError:
            print("Install uvicorn to run as web service: pip install uvicorn")
    else:
        # Run as async script
        asyncio.run(demo_main())