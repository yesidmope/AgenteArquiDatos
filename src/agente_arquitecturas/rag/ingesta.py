"""Ingesta del corpus: catálogo bibliográfico, extracción por página, fragmentación y etiquetado."""

from __future__ import annotations

import csv
import hashlib
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

_FIN_ORACION = re.compile(r"(?<=[.!?])\s+")
_CITA = re.compile(r"\(\s*(?:19|20)\d{2}[a-z]?\s*\)|\bet al\.|\bdoi\b|https?://", re.IGNORECASE)
_LINEA_DE_INDICE = re.compile(r"(?:\.\s?){5,}\s*\d+")
_REFERENCIA_NUMERADA = re.compile(r"\[\d{1,3}\]\s+[A-ZÁÉÍÓÚ][\w'’\-]*[.,]?\s")


@dataclass
class Fragmento:
    id: str
    archivo: str
    cita: str
    anio: int | None
    estado_cita: str
    pagina_inicio: int
    pagina_fin: int
    texto: str
    arquitecturas: list[str] = field(default_factory=list)
    criterios: list[str] = field(default_factory=list)
    es_referencias: bool = False

    @property
    def paginas(self) -> str:
        return f"p. {self.pagina_inicio}" if self.pagina_inicio == self.pagina_fin else f"pp. {self.pagina_inicio}-{self.pagina_fin}"

    def a_dict(self) -> dict:
        return asdict(self)


def cargar_catalogo(ruta: Path) -> dict[str, dict]:
    with open(ruta, encoding="utf-8", newline="") as f:
        return {fila["archivo"]: fila for fila in csv.DictReader(f)}


def validar_catalogo(catalogo: dict[str, dict], directorio_corpus: Path) -> tuple[list[str], list[str]]:
    """Devuelve (PDF sin entrada en el catálogo, entradas del catálogo sin PDF)."""
    pdfs = {p.name for p in directorio_corpus.glob("*.pdf")}
    return sorted(pdfs - set(catalogo)), sorted(set(catalogo) - pdfs)


def limpiar(texto: str) -> str:
    texto = re.sub(r"(\w)-\n(\w)", r"\1\2", texto)
    return re.sub(r"\s+", " ", texto).strip()


def fragmentar(paginas: list[tuple[int, str]], tamano: int, solapamiento: int, minimo: int) -> list[tuple[int, int, str]]:
    """Agrupa oraciones en fragmentos de ~`tamano` caracteres, conservando el rango de páginas de origen."""
    unidades: list[tuple[int, str]] = []
    for pagina, texto in paginas:
        for oracion in _FIN_ORACION.split(limpiar(texto)):
            # Oraciones muy largas (tablas, texto sin puntuación) se cortan en trozos.
            for i in range(0, len(oracion), tamano):
                if oracion[i:i + tamano].strip():
                    unidades.append((pagina, oracion[i:i + tamano]))

    fragmentos: list[tuple[int, int, str]] = []
    actual: list[tuple[int, str]] = []
    largo = 0
    for unidad in unidades:
        if actual and largo + len(unidad[1]) + 1 > tamano:
            fragmentos.append((actual[0][0], actual[-1][0], " ".join(t for _, t in actual)))
            arrastre: list[tuple[int, str]] = []
            acumulado = 0
            for u in reversed(actual):
                if acumulado + len(u[1]) > solapamiento:
                    break
                arrastre.insert(0, u)
                acumulado += len(u[1]) + 1
            actual, largo = arrastre, acumulado
        actual.append(unidad)
        largo += len(unidad[1]) + 1
    if actual:
        fragmentos.append((actual[0][0], actual[-1][0], " ".join(t for _, t in actual)))
    return [f for f in fragmentos if len(f[2]) >= minimo]


def etiquetar(texto: str, etiquetas: dict[str, list[str]]) -> list[str]:
    bajo = texto.lower()
    return [clave for clave, expresiones in etiquetas.items() if any(e.lower() in bajo for e in expresiones)]


def es_lista_de_referencias(texto: str, max_citas_por_1000: float) -> bool:
    """Detecta listas de referencias (autor-año o numeradas [n]) y tablas de contenido."""
    if len(_LINEA_DE_INDICE.findall(texto)) >= 3 or len(_REFERENCIA_NUMERADA.findall(texto)) >= 3:
        return True
    return len(_CITA.findall(texto)) * 1000 / max(len(texto), 1) > max_citas_por_1000


def extraer_paginas(ruta_pdf: Path) -> list[tuple[int, str]]:
    import pymupdf

    with pymupdf.open(ruta_pdf) as doc:
        return [(i + 1, pagina.get_text()) for i, pagina in enumerate(doc)]


def fragmentos_de_documento(archivo: str, paginas: list[tuple[int, str]], meta: dict, config_rag: dict) -> list[Fragmento]:
    p = config_rag["fragmentacion"]
    et = config_rag["etiquetas"]
    anio = int(meta["anio"]) if meta.get("anio") else None
    base = Path(archivo).stem
    resultado = []
    for n, (pi, pf, texto) in enumerate(fragmentar(paginas, int(p["tamano"]), int(p["solapamiento"]), int(p["minimo"]))):
        resultado.append(Fragmento(
            id=f"{base}#{n:05d}", archivo=archivo, cita=meta["cita"], anio=anio, estado_cita=meta.get("estado_cita", ""),
            pagina_inicio=pi, pagina_fin=pf, texto=texto,
            arquitecturas=etiquetar(texto, et["arquitecturas"]), criterios=etiquetar(texto, et["criterios"]),
            es_referencias=es_lista_de_referencias(texto, float(p["max_citas_por_1000"])),
        ))
    return resultado


def huella_texto(texto: str) -> str:
    return hashlib.sha1(texto.encode("utf-8")).hexdigest()
