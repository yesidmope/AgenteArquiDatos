"""Creación del LLM según .env (patrón del seminario de Agentes): Groq en la nube u Ollama local."""

from __future__ import annotations

import os

from dotenv import load_dotenv

load_dotenv()


def crear_llm(temperature: float | None = None):
    proveedor = os.getenv("LLM_PROVIDER", "ollama").lower()
    temperature = float(os.getenv("TEMPERATURE", "0")) if temperature is None else temperature
    if proveedor == "groq":
        from langchain_groq import ChatGroq

        if not os.getenv("GROQ_API_KEY"):
            raise RuntimeError("Falta GROQ_API_KEY en el entorno o en .env (ver .env.example).")
        return ChatGroq(model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"), temperature=temperature,
                        max_tokens=int(os.getenv("MAX_TOKENS", "4096")),
                        timeout=float(os.getenv("GROQ_TIMEOUT", "30")))
    if proveedor == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(model=os.getenv("OLLAMA_MODEL", "llama3.2"), temperature=temperature,
                          base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
                          num_ctx=int(os.getenv("OLLAMA_NUM_CTX", "8192")))
    raise ValueError(f"LLM_PROVIDER no soportado: {proveedor!r} (use 'groq' u 'ollama').")


def nombre_modelo(llm) -> str:
    modelo = getattr(llm, "model_name", None) or getattr(llm, "model", None) or type(llm).__name__
    return f"{type(llm).__name__}/{modelo}"
