"""Índice híbrido (vectorial + BM25) con fusión RRF y persistencia en disco."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Iterable, Sequence

import numpy as np
import yaml
from rank_bm25 import BM25Okapi

from .embeddings import ProveedorEmbeddings
from .ingesta import (Fragmento, cargar_catalogo, extraer_paginas, fragmentos_de_documento, huella_texto,
                      validar_catalogo)

_TOKEN = re.compile(r"[a-záéíóúñü0-9]+", re.IGNORECASE)
RAIZ_PROYECTO = Path(__file__).resolve().parents[3]


def tokenizar(texto: str) -> list[str]:
    return [t.lower() for t in _TOKEN.findall(texto) if len(t) > 2]


def cargar_config_rag(directorio_config: str | Path | None = None) -> tuple[dict, Path]:
    d = Path(directorio_config) if directorio_config else RAIZ_PROYECTO / "config"
    with open(d / "rag.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f), d


@dataclass
class Evidencia:
    fragmento: Fragmento
    puntaje_rrf: float
    similitud: float
    posicion_vectorial: int | None
    posicion_bm25: int | None

    def a_dict(self) -> dict:
        f = self.fragmento
        return {"id": f.id, "cita": f.cita, "paginas": f.paginas, "archivo": f.archivo, "texto": f.texto,
                "puntaje_rrf": self.puntaje_rrf, "similitud": self.similitud,
                "arquitecturas": f.arquitecturas, "criterios": f.criterios}


class IndiceRAG:
    def __init__(self, fragmentos: list[Fragmento], vectores: np.ndarray, proveedor: ProveedorEmbeddings,
                 manifiesto: dict | None = None, rrf_k: int = 60):
        if len(fragmentos) != len(vectores):
            raise ValueError("El número de fragmentos y de vectores no coincide.")
        self.fragmentos, self.vectores, self.proveedor = fragmentos, vectores, proveedor
        self.manifiesto = manifiesto or {}
        self.rrf_k = rrf_k
        self._bm25 = BM25Okapi([tokenizar(f.texto) for f in fragmentos]) if fragmentos else None

    def buscar(self, consulta: str, k: int = 8, candidatos: int = 50, arquitecturas: Iterable[str] | None = None,
               criterios: Iterable[str] | None = None, anio_minimo: int | None = None,
               incluir_referencias: bool = False, solo_citadas: bool = False) -> list[Evidencia]:
        """Recuperación híbrida: ranking vectorial y BM25 fusionados con Reciprocal Rank Fusion."""
        arq, cri = set(arquitecturas or []), set(criterios or [])

        def admitido(f: Fragmento) -> bool:
            return ((incluir_referencias or not f.es_referencias)
                    and (not arq or bool(arq & set(f.arquitecturas)))
                    and (not cri or bool(cri & set(f.criterios)))
                    and (anio_minimo is None or (f.anio or 0) >= anio_minimo)
                    and (not solo_citadas or f.estado_cita == "en_documento"))

        ids = np.array([i for i, f in enumerate(self.fragmentos) if admitido(f)], dtype=int)
        if len(ids) == 0:
            return []
        q = self.proveedor.embeber([consulta])[0]
        similitudes = self.vectores[ids] @ q
        orden_vec = ids[np.argsort(-similitudes, kind="stable")][:candidatos]
        bm25 = np.asarray(self._bm25.get_scores(tokenizar(consulta)))[ids]
        orden_local = np.argsort(-bm25, kind="stable")[:candidatos]
        orden_bm25 = ids[orden_local[bm25[orden_local] > 0]]

        pos_vec = {int(i): r for r, i in enumerate(orden_vec, 1)}
        pos_bm25 = {int(i): r for r, i in enumerate(orden_bm25, 1)}
        puntajes = {i: sum(1.0 / (self.rrf_k + p[i]) for p in (pos_vec, pos_bm25) if i in p)
                    for i in pos_vec.keys() | pos_bm25.keys()}
        mejores = sorted(puntajes, key=lambda i: (-puntajes[i], i))[:k]
        return [Evidencia(self.fragmentos[i], puntajes[i], float(self.vectores[i] @ q), pos_vec.get(i), pos_bm25.get(i))
                for i in mejores]

    def guardar(self, directorio: Path) -> None:
        directorio.mkdir(parents=True, exist_ok=True)
        with open(directorio / "fragmentos.jsonl", "w", encoding="utf-8") as f:
            for frag in self.fragmentos:
                f.write(json.dumps(frag.a_dict(), ensure_ascii=False) + "\n")
        np.save(directorio / "vectores.npy", self.vectores)
        (directorio / "manifiesto.json").write_text(json.dumps(self.manifiesto, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def cargar(cls, directorio: Path, proveedor: ProveedorEmbeddings, rrf_k: int = 60) -> "IndiceRAG":
        if not (directorio / "manifiesto.json").exists():
            raise FileNotFoundError(f"No existe un índice en {directorio}. Ejecute primero 'indexar'.")
        manifiesto = json.loads((directorio / "manifiesto.json").read_text(encoding="utf-8"))
        if manifiesto.get("embeddings") != proveedor.nombre:
            raise ValueError(f"El índice fue construido con {manifiesto.get('embeddings')} y se intenta consultar con {proveedor.nombre}.")
        with open(directorio / "fragmentos.jsonl", encoding="utf-8") as f:
            fragmentos = [Fragmento(**json.loads(linea)) for linea in f]
        return cls(fragmentos, np.load(directorio / "vectores.npy"), proveedor, manifiesto, rrf_k)


def _cargar_cache(ruta: Path) -> dict[str, np.ndarray]:
    if not ruta.exists():
        return {}
    datos = np.load(ruta)
    return dict(zip(datos["claves"].tolist(), datos["vectores"]))


def construir_indice(config_rag: dict, directorio_config: Path, proveedor: ProveedorEmbeddings,
                     extractor: Callable[[Path], list[tuple[int, str]]] = extraer_paginas,
                     progreso: Callable[[str], None] = print) -> IndiceRAG:
    """Construye el índice reutilizando los embeddings ya calculados (caché por modelo y huella del texto)."""
    raiz = directorio_config.parent
    corpus = (raiz / config_rag["directorio_corpus"]).resolve()
    destino = raiz / config_rag["directorio_indice"]
    catalogo = cargar_catalogo(directorio_config / "corpus.csv")
    sin_catalogo, sin_pdf = validar_catalogo(catalogo, corpus)
    if sin_catalogo:
        raise ValueError(f"PDF sin entrada en config/corpus.csv: {sin_catalogo}")
    if sin_pdf:
        progreso(f"Aviso: entradas del catálogo sin PDF en el corpus: {sin_pdf}")

    incluidos = [a for a, m in sorted(catalogo.items()) if m.get("incluir", "si") == "si" and a not in sin_pdf]
    fragmentos: list[Fragmento] = []
    for n, archivo in enumerate(incluidos, 1):
        frags = fragmentos_de_documento(archivo, extractor(corpus / archivo), catalogo[archivo], config_rag)
        fragmentos.extend(frags)
        progreso(f"[{n}/{len(incluidos)}] {archivo}: {len(frags)} fragmentos")

    ruta_cache = destino / "cache_embeddings.npz"
    cache = _cargar_cache(ruta_cache)
    claves = [f"{proveedor.nombre}:{huella_texto(f.texto)}" for f in fragmentos]
    pendientes = list(dict.fromkeys(c for c in claves if c not in cache))
    texto_por_clave = {c: f.texto for c, f in zip(claves, fragmentos)}
    progreso(f"Fragmentos: {len(fragmentos)}; embeddings en caché: {len(claves) - len(pendientes)}; por calcular: {len(pendientes)}")
    destino.mkdir(parents=True, exist_ok=True)
    bloque = 256
    for inicio in range(0, len(pendientes), bloque):
        lote = pendientes[inicio:inicio + bloque]
        for c, v in zip(lote, proveedor.embeber([texto_por_clave[c] for c in lote])):
            cache[c] = v
        np.savez(ruta_cache, claves=np.array(list(cache)), vectores=np.stack(list(cache.values())))
        progreso(f"  embeddings {min(inicio + bloque, len(pendientes))}/{len(pendientes)}")

    vectores = np.stack([cache[c] for c in claves]).astype(np.float32) if fragmentos else np.zeros((0, 1), dtype=np.float32)
    manifiesto = {
        "fecha": datetime.now(timezone.utc).isoformat(), "embeddings": proveedor.nombre,
        "documentos": len(incluidos), "fragmentos": len(fragmentos),
        "fragmentacion": config_rag["fragmentacion"], "corpus": str(corpus),
    }
    indice = IndiceRAG(fragmentos, vectores, proveedor, manifiesto, int(config_rag["busqueda"]["rrf_k"]))
    indice.guardar(destino)
    return indice


def cargar_indice(config_rag: dict, directorio_config: Path, proveedor: ProveedorEmbeddings) -> IndiceRAG:
    return IndiceRAG.cargar(directorio_config.parent / config_rag["directorio_indice"], proveedor,
                            int(config_rag["busqueda"]["rrf_k"]))


def evidencia_matriz(indice: IndiceRAG, config_rag: dict, alternativas: Sequence[str], criterios: Sequence[str],
                     por_celda: int = 3) -> list[dict]:
    """Busca fragmentos candidatos para respaldar cada celda (alternativa, criterio) de la matriz de capacidades."""
    consultas = config_rag["consultas_matriz"]
    filas = []
    for alt in alternativas:
        filtro_arq = [alt] if alt in config_rag["etiquetas"]["arquitecturas"] else None
        for cri in criterios:
            consulta = f"{consultas['alternativas'][alt]}: {consultas['criterios'][cri]}"
            for pos, ev in enumerate(indice.buscar(consulta, k=por_celda, arquitecturas=filtro_arq), 1):
                filas.append({"alternativa": alt, "criterio": cri, "posicion": pos, "cita": ev.fragmento.cita,
                              "paginas": ev.fragmento.paginas, "archivo": ev.fragmento.archivo,
                              "similitud": round(ev.similitud, 4), "fragmento": ev.fragmento.texto, "consulta": consulta})
    return filas
