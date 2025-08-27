#!/usr/bin/env python3
"""
Environment Variable Loader
Loads .env file and tests the memory agent
"""
import os
import sys
from pathlib import Path

def load_env_file(env_path=".env"):
    """Load environment variables from .env file manually"""
    env_file = Path(env_path)
    
    if not env_file.exists():
        print(f"❌ {env_path} file not found")
        return False
    
    print(f"📁 Loading environment from {env_path}")
    
    with open(env_file, 'r') as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            
            # Skip empty lines and comments
            if not line or line.startswith('#'):
                continue
            
            # Parse KEY=VALUE format
            if '=' in line:
                key, value = line.split('=', 1)
                key = key.strip()
                value = value.strip().strip('"').strip("'")  # Remove quotes
                
                # Set environment variable
                os.environ[key] = value
                
                # Show loaded variables (hide API keys)
                if 'KEY' in key or 'TOKEN' in key or 'SECRET' in key:
                    display_value = f"...{value[-4:]}" if len(value) > 4 else "***"
                    print(f"  ✅ {key}={display_value}")
                else:
                    print(f"  ✅ {key}={value}")
            else:
                print(f"  ⚠️  Line {line_num}: Invalid format (should be KEY=VALUE)")
    
    return True

def check_required_vars():
    """Check if required environment variables are set"""
    required_vars = {
        'OPENAI_API_KEY': 'OpenAI API Key (required for LLM)',
        'AGENT_ID': 'Agent identifier (optional)',
        'DB_PATH': 'Database path (optional)',
        'LLM_MODEL': 'LLM model name (optional)'
    }
    
    print("\n🔍 Checking environment variables:")
    
    missing_required = []
    for var, description in required_vars.items():
        value = os.getenv(var)
        if value:
            if 'KEY' in var:
                print(f"  ✅ {var}: ...{value[-4:]}")
            else:
                print(f"  ✅ {var}: {value}")
        else:
            if var == 'OPENAI_API_KEY':
                missing_required.append(var)
                print(f"  ❌ {var}: Not set ({description})")
            else:
                print(f"  ⚠️  {var}: Not set ({description})")
    
    return len(missing_required) == 0

def create_env_template():
    """Create .env template file"""
    template_content = """# Environment variables for LangGraph Memory Agent

# Required: OpenAI API Key
OPENAI_API_KEY=sk-your-openai-api-key-here

# Optional: Agent Configuration
AGENT_ID=memory_agent_1
DB_PATH=./data/agent_memory.db
LLM_MODEL=gpt-4o-mini

# Optional: LangChain Tracing
LANGCHAIN_TRACING_V2=false
LANGCHAIN_API_KEY=your-langchain-api-key-here
LANGCHAIN_PROJECT=memory-agent-dev

# Optional: Remote Agents (JSON format)
REMOTE_AGENTS={}
"""
    
    with open('.env', 'w') as f:
        f.write(template_content)
    
    print("✅ Created .env template file")

def install_dotenv():
    """Install python-dotenv if needed"""
    try:
        import dotenv
        return True
    except ImportError:
        print("📦 Installing python-dotenv...")
        import subprocess
        result = subprocess.run([sys.executable, '-m', 'pip', 'install', 'python-dotenv'], 
                               capture_output=True, text=True)
        if result.returncode == 0:
            print("✅ Installed python-dotenv")
            return True
        else:
            print(f"❌ Failed to install python-dotenv: {result.stderr}")
            return False

def test_agent_import():
    """Test importing the agent after setting environment"""
    print("\n🧪 Testing agent import...")
    
    try:
        # Try to import the memory agent
        sys.path.insert(0, '.')
        
        # Test basic imports first
        import sqlite3
        print("  ✅ SQLite3 available")
        
        import asyncio
        print("  ✅ Asyncio available")
        
        # Try LangGraph imports
        try:
            from langgraph.graph import StateGraph
            print("  ✅ LangGraph available")
        except ImportError as e:
            print(f"  ❌ LangGraph import error: {e}")
            return False
        
        # Try OpenAI import
        try:
            from langchain_openai import ChatOpenAI
            print("  ✅ LangChain OpenAI available")
        except ImportError as e:
            print(f"  ❌ LangChain OpenAI import error: {e}")
            return False
        
        # Test ChatOpenAI initialization
        api_key = os.getenv('OPENAI_API_KEY')
        if api_key and api_key != 'sk-your-openai-api-key-here':
            try:
                llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.1)
                print("  ✅ ChatOpenAI initialized successfully")
                return True
            except Exception as e:
                print(f"  ❌ ChatOpenAI initialization error: {e}")
                return False
        else:
            print("  ⚠️  OpenAI API key not set properly - skipping LLM test")
            return True
            
    except Exception as e:
        print(f"  ❌ Import test failed: {e}")
        return False

def run_memory_agent():
    """Run the memory agent with proper environment"""
    print("\n🚀 Running memory agent...")
    
    try:
        # Import and run the agent
        import longterm_mem_agent
        import asyncio
        
        # Run the main function
        asyncio.run(longterm_mem_agent.main())
        
    except Exception as e:
        print(f"❌ Error running memory agent: {e}")
        return False
    
    return True

def main():
    """Main setup and test function"""
    print("🔧 LangGraph Memory Agent - Environment Setup")
    print("=" * 60)
    
    # Check if .env file exists
    env_file = Path('.env')
    if not env_file.exists():
        print("❌ .env file not found")
        create_env_template()
        print("\n📝 Please edit .env file and add your OpenAI API key, then run this script again")
        return
    
    # Load environment variables
    if not load_env_file():
        return
    
    # Check required variables
    if not check_required_vars():
        print("\n❌ Missing required environment variables")
        print("📝 Please edit .env file and add your OpenAI API key")
        return
    
    # Test imports
    if not test_agent_import():
        print("\n❌ Import tests failed")
        print("💡 Try installing missing packages:")
        print("   pip install langgraph langchain-openai langchain-core")
        return
    
    # Try to run the agent
    print("\n" + "=" * 60)
    print("🎉 Environment setup complete! Running agent...")
    run_memory_agent()

if __name__ == "__main__":
    main()