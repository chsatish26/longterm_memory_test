#!/usr/bin/env python3
"""
Complete Usage Guide for LangGraph Memory Agent
Shows all payload formats and usage examples
"""
import asyncio
import json
import os
from pathlib import Path

# Load environment if needed
def load_env():
    env_file = Path('.env')
    if env_file.exists():
        with open(env_file, 'r') as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith('#') and '=' in line:
                    key, value = line.split('=', 1)
                    os.environ[key.strip()] = value.strip().strip('"').strip("'")

load_env()

# Import the agent (avoid circular import)
import longterm_mem_agent as agent_module
from langchain_core.messages import HumanMessage, AIMessage

class AgentUsageDemo:
    """Demo class showing how to use the memory agent"""
    
    def __init__(self):
        # Configuration for the agent
        self.config = agent_module.AgentConfig(
            agent_id="demo_agent",
            db_path="./data/demo_memory.db",
            llm_model="gpt-4o-mini",
            remote_agents={
                "specialist_agent": "http://localhost:8001",
                "research_agent": "http://localhost:8002"
            }
        )
        
        self.agent = agent_module.MemoryAgent(self.config)
    
    async def example_1_basic_conversation(self):
        """Example 1: Basic conversation with memory storage"""
        print("\n" + "="*60)
        print("📝 EXAMPLE 1: Basic Conversation")
        print("="*60)
        
        # Basic payload format
        payload = {
            "messages": [
                HumanMessage(content="Hi! I'm working on a Python web application using FastAPI and PostgreSQL. Can you remember this?")
            ],
            "agent_id": "demo_agent",
            "conversation_id": "conv_001",
            "user_id": "user_123",
            "memory_context": {},
            "remote_responses": {}
        }
        
        print("📤 INPUT PAYLOAD:")
        print(json.dumps(self._serialize_payload(payload), indent=2))
        
        # Invoke the agent
        result = await self.agent.invoke(payload)
        
        print("\n📥 OUTPUT RESULT:")
        print(json.dumps(self._serialize_result(result), indent=2))
        
        return result
    
    async def example_2_memory_retrieval(self):
        """Example 2: Asking agent to recall information"""
        print("\n" + "="*60)
        print("🧠 EXAMPLE 2: Memory Retrieval")
        print("="*60)
        
        payload = {
            "messages": [
                HumanMessage(content="What programming projects am I working on?")
            ],
            "agent_id": "demo_agent", 
            "conversation_id": "conv_001",  # Same conversation
            "user_id": "user_123"
        }
        
        print("📤 INPUT PAYLOAD:")
        print(json.dumps(self._serialize_payload(payload), indent=2))
        
        result = await self.agent.invoke(payload)
        
        print("\n📥 OUTPUT RESULT:")
        print(json.dumps(self._serialize_result(result), indent=2))
        
        return result
    
    async def example_3_tool_usage(self):
        """Example 3: Explicitly using memory tools"""
        print("\n" + "="*60)
        print("🛠️ EXAMPLE 3: Using Memory Tools")
        print("="*60)
        
        payload = {
            "messages": [
                HumanMessage(content="Store this important information: I'm the lead developer on Project Phoenix, deadline is December 15th, using React and Node.js. Tag this as 'project' and 'urgent'.")
            ],
            "agent_id": "demo_agent",
            "conversation_id": "conv_002",
            "user_id": "user_123"
        }
        
        print("📤 INPUT PAYLOAD:")
        print(json.dumps(self._serialize_payload(payload), indent=2))
        
        result = await self.agent.invoke(payload)
        
        print("\n📥 OUTPUT RESULT:")
        print(json.dumps(self._serialize_result(result), indent=2))
        
        return result
    
    async def example_4_agent_communication(self):
        """Example 4: Inter-agent communication (simulated)"""
        print("\n" + "="*60)
        print("🤖 EXAMPLE 4: Agent Communication")
        print("="*60)
        
        payload = {
            "messages": [
                HumanMessage(content="Ask the specialist agent about best practices for FastAPI authentication")
            ],
            "agent_id": "demo_agent",
            "conversation_id": "conv_003", 
            "user_id": "user_123"
        }
        
        print("📤 INPUT PAYLOAD:")
        print(json.dumps(self._serialize_payload(payload), indent=2))
        
        result = await self.agent.invoke(payload)
        
        print("\n📥 OUTPUT RESULT:")
        print(json.dumps(self._serialize_result(result), indent=2))
        
        return result
    
    async def example_5_web_api_usage(self):
        """Example 5: Using as web API"""
        print("\n" + "="*60)
        print("🌐 EXAMPLE 5: Web API Usage")
        print("="*60)
        
        # This shows how you'd call it via HTTP API
        api_payload = {
            "input": {
                "messages": [
                    {"type": "human", "content": "Remember that I prefer Docker for deployment"}
                ],
                "agent_id": "demo_agent",
                "conversation_id": "conv_004",
                "user_id": "user_123"
            }
        }
        
        print("📤 HTTP API PAYLOAD (POST /invoke):")
        print(json.dumps(api_payload, indent=2))
        
        print("\n💡 cURL Example:")
        curl_example = f"""curl -X POST http://localhost:8000/invoke \\
  -H "Content-Type: application/json" \\
  -d '{json.dumps(api_payload)}'"""
        print(curl_example)
        
        # Simulate the API call locally
        result = await self.agent.invoke(api_payload["input"])
        
        print("\n📥 API RESPONSE:")
        print(json.dumps(self._serialize_result(result), indent=2))
    
    def show_payload_schemas(self):
        """Show all payload schemas and formats"""
        print("\n" + "="*60)
        print("📋 PAYLOAD SCHEMAS & FORMATS")  
        print("="*60)
        
        schemas = {
            "basic_invoke": {
                "description": "Basic agent invocation",
                "required_fields": ["messages", "agent_id", "conversation_id"],
                "optional_fields": ["user_id", "memory_context", "remote_responses"],
                "example": {
                    "messages": [
                        {"type": "human", "content": "Your message here"}
                    ],
                    "agent_id": "your_agent_id",
                    "conversation_id": "unique_conversation_id",
                    "user_id": "optional_user_id",
                    "memory_context": {},
                    "remote_responses": {}
                }
            },
            
            "web_api": {
                "description": "HTTP API format",
                "endpoint": "POST /invoke",
                "format": {
                    "input": {
                        "messages": "List of message objects",
                        "agent_id": "Agent identifier", 
                        "conversation_id": "Conversation identifier",
                        "user_id": "Optional user identifier"
                    }
                }
            },
            
            "message_types": {
                "human_message": {
                    "type": "human",
                    "content": "The human's message text"
                },
                "ai_message": {
                    "type": "ai", 
                    "content": "The AI's response text"
                }
            },
            
            "memory_operations": {
                "store_memory": {
                    "tool": "store_memory_tool",
                    "parameters": {
                        "content": "Information to store",
                        "entry_type": "Optional: general, project, preference, etc.",
                        "importance_score": "Optional: 0.0-1.0",
                        "tags": "Optional: comma-separated tags"
                    }
                },
                "retrieve_memories": {
                    "tool": "retrieve_memories_tool", 
                    "parameters": {
                        "query": "Optional: search query",
                        "entry_type": "Optional: filter by type",
                        "limit": "Optional: max results (default 5)"
                    }
                }
            }
        }
        
        for schema_name, schema_info in schemas.items():
            print(f"\n🔹 {schema_name.upper()}:")
            print(json.dumps(schema_info, indent=2))
    
    def show_response_formats(self):
        """Show response/output formats"""
        print("\n" + "="*60)
        print("📤 RESPONSE FORMATS")
        print("="*60)
        
        response_formats = {
            "basic_response": {
                "description": "Standard agent response",
                "format": {
                    "messages": [
                        "List of all messages in conversation",
                        "Includes original human message and AI response"
                    ],
                    "agent_id": "The agent identifier",
                    "conversation_id": "The conversation identifier",
                    "memory_context": "Any memory context used",
                    "remote_responses": "Responses from other agents"
                }
            },
            
            "message_structure": {
                "description": "Structure of message objects in response",
                "human_message": {
                    "content": "The message text",
                    "additional_kwargs": {},
                    "response_metadata": {},
                    "id": "unique_message_id"
                },
                "ai_message": {
                    "content": "The AI response text",
                    "additional_kwargs": {"refusal": None},
                    "response_metadata": {
                        "token_usage": "Token usage statistics",
                        "model_name": "Model used",
                        "finish_reason": "Completion reason"
                    },
                    "id": "unique_response_id",
                    "usage_metadata": "Detailed usage stats"
                }
            },
            
            "tool_responses": {
                "description": "When agent uses tools",
                "tool_calls": [
                    {
                        "name": "tool_name",
                        "args": {"param": "value"},
                        "id": "tool_call_id"
                    }
                ],
                "tool_messages": [
                    {
                        "content": "Tool execution result",
                        "tool_call_id": "matching_tool_call_id"
                    }
                ]
            }
        }
        
        for format_name, format_info in response_formats.items():
            print(f"\n🔹 {format_name.upper()}:")
            print(json.dumps(format_info, indent=2))
    
    def _serialize_payload(self, payload):
        """Convert payload to JSON-serializable format"""
        serialized = {}
        for key, value in payload.items():
            if key == "messages":
                serialized[key] = [
                    {
                        "type": "human" if isinstance(msg, HumanMessage) else "ai",
                        "content": msg.content
                    }
                    for msg in value
                ]
            else:
                serialized[key] = value
        return serialized
    
    def _serialize_result(self, result):
        """Convert result to JSON-serializable format"""
        serialized = {}
        for key, value in result.items():
            if key == "messages":
                serialized[key] = [
                    {
                        "type": "human" if isinstance(msg, HumanMessage) else "ai",
                        "content": msg.content,
                        "id": getattr(msg, 'id', None)
                    }
                    for msg in value
                ]
            else:
                serialized[key] = value
        return serialized

async def main():
    """Run all examples"""
    print("🚀 LangGraph Memory Agent - Complete Usage Guide")
    print("=" * 80)
    
    try:
        demo = AgentUsageDemo()
        
        # Show schemas first
        demo.show_payload_schemas()
        demo.show_response_formats()
        
        # Run examples
        await demo.example_1_basic_conversation()
        await demo.example_2_memory_retrieval()
        await demo.example_3_tool_usage()
        await demo.example_4_agent_communication()
        await demo.example_5_web_api_usage()
        
        print("\n" + "="*80)
        print("🎉 All examples completed successfully!")
        print("="*80)
        
        # Show memory contents
        print("\n💾 STORED MEMORIES:")
        memories = demo.agent.memory.retrieve_memories(limit=10)
        for i, memory in enumerate(memories, 1):
            print(f"{i}. [{memory['entry_type']}] {memory['content'][:60]}...")
            print(f"   Tags: {memory['tags']}, Score: {memory['importance_score']}")
        
    except Exception as e:
        print(f"❌ Error running examples: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    asyncio.run(main())