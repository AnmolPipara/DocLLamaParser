import os
from dotenv import load_dotenv, set_key

# Define paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ENV_PATH = os.path.join(BASE_DIR, ".env")
DB_DIR = os.path.join(BASE_DIR, "vector_db")

# Load environment variables from the local .env file
if os.path.exists(ENV_PATH):
    load_dotenv(ENV_PATH, override=True)
else:
    # Create an empty .env file if it doesn't exist
    with open(ENV_PATH, "w") as f:
        f.write("# RAG Chatbot Terminal Settings\n")
    load_dotenv(ENV_PATH)

def get_config():
    """Returns the current configuration dict."""
    # Reload environment to ensure we capture updates
    load_dotenv(ENV_PATH, override=True)
    return {
        "LLAMA_CLOUD_API_KEY": os.getenv("LLAMA_CLOUD_API_KEY", ""),
        "LLM_PROVIDER": os.getenv("LLM_PROVIDER", "gemini").lower(),
        "GOOGLE_API_KEY": os.getenv("GOOGLE_API_KEY", ""),
        "OPENAI_API_KEY": os.getenv("OPENAI_API_KEY", ""),
        "OLLAMA_BASE_URL": os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        "OLLAMA_CHAT_MODEL": os.getenv("OLLAMA_CHAT_MODEL", "llama3"),
        "OLLAMA_EMBEDDING_MODEL": os.getenv("OLLAMA_EMBEDDING_MODEL", "nomic-embed-text"),
        "DB_DIR": DB_DIR,
    }

def update_config_key(key: str, value: str):
    """Updates a configuration key in the environment and writes it back to .env."""
    os.environ[key] = value
    try:
        set_key(ENV_PATH, key, value)
        return True
    except Exception as e:
        print(f"Error saving key {key} to .env: {e}")
        return False

def validate_config(provider=None):
    """Validates if the required keys are present for the chosen LLM provider and LlamaParse."""
    config = get_config()
    prov = provider or config["LLM_PROVIDER"]
    
    issues = []
    if not config["LLAMA_CLOUD_API_KEY"]:
        issues.append("LLAMA_CLOUD_API_KEY (Required for high-quality document parsing)")
        
    if prov == "gemini" and not config["GOOGLE_API_KEY"]:
        issues.append("GOOGLE_API_KEY (Required for Gemini provider)")
    elif prov == "openai" and not config["OPENAI_API_KEY"]:
        issues.append("OPENAI_API_KEY (Required for OpenAI provider)")
    elif prov not in ["gemini", "openai", "ollama"]:
        issues.append(f"Invalid LLM_PROVIDER: {prov}. Must be one of: gemini, openai, ollama")
        
    return len(issues) == 0, issues
