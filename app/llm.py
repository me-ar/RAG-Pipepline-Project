"""Choose the LLM backend with LLM_BACKEND in .env.

groq (default): hosted. Needs GROQ_API_KEY from https://console.groq.com
ollama:         local, no key. Install https://ollama.com and run `ollama pull llama3`
"""

import os

from dotenv import load_dotenv

load_dotenv()


def get_llm():
    backend = os.getenv("LLM_BACKEND", "groq")
    if backend == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(model=os.getenv("OLLAMA_MODEL", "llama3"), temperature=0)
    if backend == "groq":
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise RuntimeError("GROQ_API_KEY is not set. Add it to .env, or set LLM_BACKEND=ollama.")
        from langchain_groq import ChatGroq

        return ChatGroq(model=os.getenv("GROQ_MODEL", "openai/gpt-oss-20b"), temperature=0, api_key=api_key)
    raise RuntimeError(f"Unknown LLM_BACKEND {backend!r}. Use 'groq' or 'ollama'.")
