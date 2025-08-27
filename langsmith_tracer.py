#!/usr/bin/env python3
"""
Simplified LangSmith Tracer for Memory Agent
No threading issues - patches on first use
"""

import os
import json
import time
import uuid
from datetime import datetime, timezone
from typing import Dict, Any, List, Optional

# Load environment variables
def _load_env():
    from pathlib import Path
    env_file = Path('.env')
    if env_file.exists():
        with open(env_file, 'r') as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith('#') and '=' in line:
                    key, value = line.split('=', 1)
                    os.environ[key.strip()] = value.strip().strip('"').strip("'")

_load_env()

# Check if LangSmith is configured
LANGSMITH_ENABLED = bool(
    os.getenv('LANGCHAIN_API_KEY') and 
    os.getenv('LANGCHAIN_TRACING_V2', '').lower() == 'true'
)

class SimpleMemoryTracer:
    """Simple tracer without threading complications"""
    
    def __init__(self):
        self.session_id = str(uuid.uuid4())
        self.langsmith_client = None
        self.project_name = os.getenv('LANGCHAIN_PROJECT', 'memory-agent-traces')
        
        if LANGSMITH_ENABLED:
            self._init_langsmith()
    
    def _init_langsmith(self):
        """Initialize LangSmith client"""
        try:
            from langsmith import Client
            self.langsmith_client = Client(
                api_url=os.getenv('LANGCHAIN_ENDPOINT', 'https://api.smith.langchain.com'),
                api_key=os.getenv('LANGCHAIN_API_KEY')
            )
            print("✅ LangSmith client initialized")
        except ImportError:
            print("⚠️  LangSmith not installed. Install with: pip install langsmith")
            return False
        except Exception as e:
            print(f"❌ Failed to initialize LangSmith client: {e}")
            return False
        return True
    
    def trace_memory_operation(self, operation: str, details: Dict[str, Any], result: Any = None, error: str = None):
        """Trace memory operations"""
        if not self.langsmith_client:
            return
            
        try:
            run_id = str(uuid.uuid4())
            
            self.langsmith_client.create_run(
                name=f"memory_{operation}",
                id=run_id,
                run_type="tool",
                inputs=details,
                outputs={"result": result, "error": error},
                project_name=self.project_name,
                start_time=datetime.now(timezone.utc),
                end_time=datetime.now(timezone.utc),
                tags=[f"memory_{operation}", "memory_agent", "sqlite"],
                error=error,
                extra={
                    "session_id": self.session_id,
                    "operation_type": "memory"
                }
            )
            
        except Exception as e:
            # Silently fail tracing to not break the agent
            pass
    
    def trace_api_call(self, endpoint: str, method: str, payload: Dict, response: Dict, duration: float, error: str = None):
        """Trace API calls"""
        if not self.langsmith_client:
            return
            
        try:
            run_id = str(uuid.uuid4())
            
            self.langsmith_client.create_run(
                name=f"api_{method.lower()}_{endpoint.replace('/', '_')}",
                id=run_id,
                run_type="chain",
                inputs={"endpoint": endpoint, "method": method, "payload": payload},
                outputs={"response": response, "duration_ms": duration * 1000},
                project_name=self.project_name,
                start_time=datetime.now(timezone.utc),
                end_time=datetime.now(timezone.utc),
                tags=["api_call", "memory_agent", endpoint],
                error=error,
                extra={
                    "session_id": self.session_id,
                    "http_method": method,
                    "duration_ms": duration * 1000
                }
            )
            
        except Exception as e:
            # Silently fail tracing to not break the agent
            pass

# Global tracer instance
tracer = SimpleMemoryTracer()

# Monkey patch approach - safer than threading
class TracedMemoryMixin:
    """Mixin to add tracing to any memory class"""
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._tracer = tracer
    
    def store_memory(self, content: str, entry_type: str = "general", 
                    conversation_id: str = None, tags: List[str] = None,
                    importance_score: float = 0.5) -> str:
        
        details = {
            "content": content[:100] + "..." if len(content) > 100 else content,
            "entry_type": entry_type,
            "conversation_id": conversation_id,
            "tags": tags,
            "importance_score": importance_score,
            "agent_id": getattr(self, 'agent_id', 'unknown')
        }
        
        try:
            # Call parent method
            result = super().store_memory(content, entry_type, conversation_id, tags, importance_score)
            
            # Trace the operation
            self._tracer.trace_memory_operation(
                operation="store",
                details=details,
                result={"memory_id": result, "success": True}
            )
            
            return result
            
        except Exception as e:
            # Trace the error
            self._tracer.trace_memory_operation(
                operation="store", 
                details=details,
                error=str(e)
            )
            raise
    
    def retrieve_memories(self, query: str = None, entry_type: str = None,
                         conversation_id: str = None, limit: int = 10) -> List[Dict]:
        
        details = {
            "query": query,
            "entry_type": entry_type,
            "conversation_id": conversation_id,
            "limit": limit,
            "agent_id": getattr(self, 'agent_id', 'unknown')
        }
        
        try:
            # Call parent method
            result = super().retrieve_memories(query, entry_type, conversation_id, limit)
            
            # Trace the operation  
            self._tracer.trace_memory_operation(
                operation="retrieve",
                details=details,
                result={
                    "count": len(result),
                    "memories": [{"id": m["id"], "type": m["entry_type"]} for m in result[:3]]
                }
            )
            
            return result
            
        except Exception as e:
            # Trace the error
            self._tracer.trace_memory_operation(
                operation="retrieve",
                details=details, 
                error=str(e)
            )
            raise

# Simple approach: Just enhance the agent's invoke method
original_agent_invoke = None

def trace_agent_invoke(original_invoke):
    """Decorator to trace agent invocations"""
    async def traced_invoke(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        start_time = time.time()
        
        # Simplified payload for tracing
        trace_payload = {
            "agent_id": input_data.get("agent_id", "unknown"),
            "conversation_id": input_data.get("conversation_id", "unknown"),
            "user_id": input_data.get("user_id", "unknown"),
            "message_count": len(input_data.get("messages", [])),
            "has_memory_context": bool(input_data.get("memory_context")),
        }
        
        # Get first message content for tracing (truncated)
        if input_data.get("messages"):
            first_msg = input_data["messages"][0]
            if hasattr(first_msg, 'content'):
                content = first_msg.content[:100] + "..." if len(first_msg.content) > 100 else first_msg.content
                trace_payload["first_message"] = content
        
        try:
            # Call original method
            result = await original_invoke(self, input_data)
            
            duration = time.time() - start_time
            
            # Simplified response for tracing
            trace_response = {
                "success": True,
                "message_count": len(result.get("messages", [])),
                "agent_id": result.get("agent_id"),
                "conversation_id": result.get("conversation_id"),
            }
            
            # Get last AI message for tracing (truncated)
            if result.get("messages"):
                for msg in reversed(result["messages"]):
                    if hasattr(msg, 'content') and hasattr(msg, 'type'):
                        if getattr(msg, 'type', None) == 'ai' or 'AI' in str(type(msg)):
                            content = msg.content[:100] + "..." if len(msg.content) > 100 else msg.content
                            trace_response["ai_response"] = content
                            break
            
            # Trace the API call
            tracer.trace_api_call(
                endpoint="/invoke",
                method="POST", 
                payload=trace_payload,
                response=trace_response,
                duration=duration
            )
            
            return result
            
        except Exception as e:
            duration = time.time() - start_time
            
            tracer.trace_api_call(
                endpoint="/invoke",
                method="POST",
                payload=trace_payload,
                response={"error": str(e)},
                duration=duration,
                error=str(e)
            )
            
            raise
    
    return traced_invoke

def patch_agent_class():
    """Patch agent classes found in sys.modules"""
    import sys
    
    modules_to_check = list(sys.modules.keys())
    
    for module_name in modules_to_check:
        if module_name in sys.modules:
            module = sys.modules[module_name]
            
            # Look for MemoryAgent class
            if hasattr(module, 'MemoryAgent'):
                agent_class = getattr(module, 'MemoryAgent')
                
                # Patch the invoke method if not already patched
                if not hasattr(agent_class, '_original_invoke'):
                    agent_class._original_invoke = agent_class.invoke
                    agent_class.invoke = trace_agent_invoke(agent_class._original_invoke)
                    print(f"✅ Patched {module_name}.MemoryAgent.invoke with tracing")
                    return True
    
    return False

# Simple initialization
def init_tracing():
    """Initialize tracing"""
    if LANGSMITH_ENABLED:
        print("📊 LangSmith tracing enabled")
        print(f"   Project: {tracer.project_name}")
        print(f"   Endpoint: {os.getenv('LANGCHAIN_ENDPOINT', 'https://api.smith.langchain.com')}")
        print("🔍 LangSmith tracer module loaded")
        print(f"   📤 Traces will be sent to: {tracer.project_name}")
        
        # Try to patch immediately
        if not patch_agent_class():
            # Schedule for later
            import atexit
            atexit.register(patch_agent_class)
    else:
        print("⚠️  LangSmith tracing not enabled (missing LANGCHAIN_API_KEY or LANGCHAIN_TRACING_V2)")
        print("🔍 LangSmith tracer module loaded")
        print("   📝 Traces will be logged locally only")

# Initialize when imported
init_tracing()

# Export main functions
__all__ = ['tracer', 'TracedMemoryMixin', 'LANGSMITH_ENABLED']