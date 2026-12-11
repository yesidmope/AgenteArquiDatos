"""Proveedores de embeddings. Ollama local por defecto (gratuito, sin enviar datos a terceros)."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Protocol, Sequence

import numpy as np


class ProveedorEmbeddings(Protocol):
    nombre: str

    def embeber(self, textos: Sequence[str]) -> np.ndarray: ...


def normalizar_filas(m: np.ndarray) -> np.ndarray:
    normas = np.linalg.norm(m, axis=1, keepdims=True)
    return m / np.where(normas == 0, 1.0, normas)


class EmbeddingsOllama:
    def __init__(self, modelo: str, url: str = "http://localhost:11434", lote: int = 16, timeout: float = 300):
        self.modelo, self.url, self.lote, self.timeout = modelo, url.rstrip("/"), lote, timeout
        self.nombre = f"ollama/{modelo}"

    def _solicitar(self, textos: list[str]) -> list[list[float]]:
        cuerpo = json.dumps({"model": self.modelo, "input": textos}).encode("utf-8")
        solicitud = urllib.request.Request(f"{self.url}/api/embed", data=cuerpo, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(solicitud, timeout=self.timeout) as r:
                return json.loads(r.read())["embeddings"]
        except urllib.error.URLError as e:
            raise RuntimeError(
                f"No se pudo consultar Ollama en {self.url} con el modelo '{self.modelo}'. "
                f"Verifique que Ollama esté activo y ejecute 'ollama pull {self.modelo}'. Detalle: {e}") from e

    def embeber(self, textos: Sequence[str]) -> np.ndarray:
        vectores: list[list[float]] = []
        for i in range(0, len(textos), self.lote):
            vectores.extend(self._solicitar(list(textos[i:i + self.lote])))
        return normalizar_filas(np.asarray(vectores, dtype=np.float32))


def crear_proveedor(config_rag: dict) -> ProveedorEmbeddings:
    e = config_rag["embeddings"]
    if e["proveedor"] == "ollama":
        # OLLAMA_URL permite apuntar a un servicio Ollama remoto (p. ej. en Railway).
        url = os.getenv("OLLAMA_URL", e.get("url", "http://localhost:11434"))
        return EmbeddingsOllama(e["modelo"], url, int(e.get("lote", 16)))
    raise ValueError(f"Proveedor de embeddings no soportado: {e['proveedor']!r}.")
