"""Herramientas bibliográficas del autor (no del agente): verificación del catálogo y búsqueda de literatura.

Consultan APIs REST académicas gratuitas (patrón de la Sesión 3 del seminario):
- Crossref (sin clave) para verificar DOI, autores, año y revista de cada PDF del catálogo.
- OpenAlex para buscar literatura candidata (con Crossref como respaldo si OpenAlex falla o agota la cuota).

No se usan dentro del agente en tiempo de ejecución para no introducir fuentes ajenas al corpus validado.
"""

from __future__ import annotations

import difflib
import json
import os
import re
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from typing import Callable

AGENTE_HTTP = "agente-arquitecturas/0.1 (trabajo de grado MADSI)"
UMBRAL_SIMILITUD = 0.85


def _obtener_json(url: str, parametros: dict, timeout: float = 20, reintentos: int = 4) -> dict:
    consulta = urllib.parse.urlencode({k: v for k, v in parametros.items() if v not in (None, "")})
    solicitud = urllib.request.Request(f"{url}?{consulta}", headers={"User-Agent": AGENTE_HTTP})
    for intento in range(reintentos + 1):
        try:
            with urllib.request.urlopen(solicitud, timeout=timeout) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            # 429/503: límite de tasa del servicio; se espera lo indicado en Retry-After o un retroceso exponencial.
            if e.code in (429, 503) and intento < reintentos:
                espera = e.headers.get("Retry-After")
                time.sleep(float(espera) if espera and espera.isdigit() else 2 ** (intento + 1))
                continue
            raise RuntimeError(f"Error consultando {url}: {e}") from e
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as e:
            raise RuntimeError(f"Error consultando {url}: {e}") from e
    raise RuntimeError(f"Error consultando {url}: reintentos agotados")


def normalizar_titulo(texto: str) -> str:
    texto = unicodedata.normalize("NFKD", texto).encode("ascii", "ignore").decode()
    texto = re.sub(r"\([^)]*\)", " ", texto)  # p. ej. "(2nd ed.)" o "(Gartner)"
    return re.sub(r"[^a-z0-9]+", " ", texto.lower()).strip()


def _apellido(autor: dict) -> str:
    if autor.get("family"):
        return autor["family"]
    nombre = autor.get("name", "").strip()
    return nombre.split()[-1] if nombre else ""


def similitud(a: str, b: str) -> float:
    na, nb = normalizar_titulo(a), normalizar_titulo(b)
    corto, largo = sorted((na, nb), key=len)
    # Título con o sin subtítulo: uno es el inicio del otro.
    if len(corto) >= 25 and largo.startswith(corto):
        return max(0.95, difflib.SequenceMatcher(None, na, nb).ratio())
    return difflib.SequenceMatcher(None, na, nb).ratio()


def cita_apa(apellidos: list[str], anio: int | None) -> str:
    anio_txt = str(anio) if anio else "s. f."
    if not apellidos:
        return f"(autor por verificar) ({anio_txt})"
    if len(apellidos) == 1:
        return f"{apellidos[0]} ({anio_txt})"
    if len(apellidos) == 2:
        return f"{apellidos[0]} & {apellidos[1]} ({anio_txt})"
    return f"{apellidos[0]} et al. ({anio_txt})"


def _anio(item: dict, campo: str) -> int | None:
    partes = (item.get(campo) or {}).get("date-parts") or [[None]]
    return partes[0][0] if partes and partes[0] else None


def _registro_crossref(item: dict) -> dict:
    return {
        "titulo": (item.get("title") or [""])[0],
        "doi": item.get("DOI", ""),
        "anio": _anio(item, "issued"),
        "anio_impreso": _anio(item, "published-print"),
        "anio_en_linea": _anio(item, "published-online"),
        "apellidos": [_apellido(a) for a in item.get("author", [])],
        "revista": (item.get("container-title") or [""])[0],
        "tipo": item.get("type", ""),
        "citas": item.get("is-referenced-by-count"),
        "acceso_abierto": "",
        "fuente_api": "crossref",
    }


def buscar_crossref(consulta: str, filas: int = 3, desde: int | None = None) -> list[dict]:
    datos = _obtener_json("https://api.crossref.org/works", {
        "query.bibliographic": consulta, "rows": filas, "mailto": os.getenv("CROSSREF_MAILTO"),
        "filter": f"from-pub-date:{desde}-01-01" if desde else None,
        "select": "DOI,title,author,issued,published-print,published-online,container-title,type,is-referenced-by-count",
    })
    return [_registro_crossref(i) for i in datos["message"]["items"]]


def _registro_openalex(w: dict) -> dict:
    fuente = ((w.get("primary_location") or {}).get("source") or {})
    return {
        "titulo": w.get("title") or "",
        "doi": (w.get("doi") or "").replace("https://doi.org/", ""),
        "anio": w.get("publication_year"),
        "apellidos": [a["author"]["display_name"].split()[-1] for a in w.get("authorships", []) if a.get("author")],
        "revista": fuente.get("display_name") or "",
        "tipo": w.get("type", ""),
        "citas": w.get("cited_by_count"),
        "acceso_abierto": (w.get("open_access") or {}).get("oa_url") or "",
        "fuente_api": "openalex",
    }


def buscar_openalex(consulta: str, filas: int = 10, desde: int | None = None) -> list[dict]:
    """Resultados por relevancia (ordenar por citas en la API devolvería obras muy citadas pero ajenas a la consulta)."""
    filtros = ["type:article|preprint|review|book-chapter"]
    if desde:
        filtros.append(f"from_publication_date:{desde}-01-01")
    datos = _obtener_json("https://api.openalex.org/works", {
        "search": consulta, "per-page": filas, "filter": ",".join(filtros),
        "select": "doi,title,publication_year,authorships,primary_location,cited_by_count,open_access,type",
        "api_key": os.getenv("OPENALEX_API_KEY"), "mailto": os.getenv("CROSSREF_MAILTO"),
    })
    return [_registro_openalex(w) for w in datos.get("results", [])]


def comparar_con_catalogo(meta: dict, candidatos: list[dict]) -> dict:
    """Elige el candidato más parecido por título y lista discrepancias con el catálogo."""
    fila = {"archivo": meta["archivo"], "cita_actual": meta["cita"], "anio_actual": meta.get("anio", ""),
            "titulo_actual": meta.get("titulo", ""), "estado_cita": meta.get("estado_cita", "")}
    if not candidatos:
        return {**fila, "resultado": "sin_resultados"}
    mejor = max(candidatos, key=lambda c: similitud(meta.get("titulo", ""), c["titulo"]))
    sim = similitud(meta.get("titulo", ""), mejor["titulo"])
    discrepancias = []
    if sim >= UMBRAL_SIMILITUD:
        anios = {a for a in (mejor["anio"], mejor.get("anio_impreso"), mejor.get("anio_en_linea")) if a}
        if anios and str(meta.get("anio", "")) not in {str(a) for a in anios}:
            discrepancias.append(f"año {meta.get('anio') or '?'} -> {'/'.join(str(a) for a in sorted(anios))}")
        primer = normalizar_titulo(mejor["apellidos"][0]) if mejor["apellidos"] else ""
        if primer and not any(p in normalizar_titulo(meta["cita"]).split() for p in primer.split()):
            discrepancias.append(f"primer autor -> {mejor['apellidos'][0]}")
    return {
        **fila,
        "resultado": "coincide" if sim >= UMBRAL_SIMILITUD else "sin_coincidencia_confiable",
        "similitud": round(sim, 3), "titulo_encontrado": mejor["titulo"], "doi": mejor["doi"],
        "anio_encontrado": mejor["anio"], "anio_impreso": mejor.get("anio_impreso"), "anio_en_linea": mejor.get("anio_en_linea"),
        "autores": "; ".join(mejor["apellidos"][:6]),
        "revista": mejor["revista"], "tipo": mejor["tipo"], "citas": mejor["citas"], "fuente_api": mejor.get("fuente_api", ""),
        "cita_propuesta": cita_apa(mejor["apellidos"], mejor["anio"]) if sim >= UMBRAL_SIMILITUD else "",
        "discrepancias": "; ".join(discrepancias),
    }


def verificar_catalogo(catalogo: dict[str, dict], buscar: Callable[[str], list[dict]] = buscar_crossref,
                       pausa_s: float = 1.0, progreso: Callable[[str], None] = print,
                       buscar_respaldo: Callable[[str], list[dict]] | None = lambda t: buscar_openalex(t, filas=3)) -> list[dict]:
    """Busca cada título en Crossref; si no hay coincidencia confiable, intenta en OpenAlex (que indexa arXiv)."""
    filas = []
    for n, (archivo, meta) in enumerate(sorted(catalogo.items()), 1):
        consulta = meta.get("titulo") or meta["cita"]
        meta_completa = {**meta, "archivo": archivo}
        try:
            fila = comparar_con_catalogo(meta_completa, buscar(consulta))
        except RuntimeError as e:
            fila = {"archivo": archivo, "cita_actual": meta["cita"], "resultado": f"error: {e}"}
        if buscar_respaldo and fila["resultado"] != "coincide":
            try:
                respaldo = comparar_con_catalogo(meta_completa, buscar_respaldo(consulta))
                if respaldo["resultado"] == "coincide" or fila["resultado"].startswith("error"):
                    fila = respaldo
            except RuntimeError:
                pass
        filas.append(fila)
        progreso(f"[{n}/{len(catalogo)}] {fila['resultado']:<26} {fila.get('fuente_api', ''):<9} {archivo[:60]}")
        time.sleep(pausa_s)
    return filas


def buscar_literatura(consulta: str, catalogo: dict[str, dict], filas: int = 10, desde: int | None = 2019,
                      por_citas: bool = False) -> list[dict]:
    """Busca por relevancia en OpenAlex (o Crossref si falla) y marca lo que ya está en el corpus.
    Con `por_citas`, reordena por citas los resultados relevantes obtenidos."""
    try:
        resultados = buscar_openalex(consulta, filas, desde)
    except RuntimeError:
        resultados = buscar_crossref(consulta, filas, desde)
    if por_citas:
        resultados.sort(key=lambda r: r["citas"] or 0, reverse=True)
    titulos_corpus = [m.get("titulo", "") for m in catalogo.values()]
    for r in resultados:
        r["en_corpus"] = any(similitud(r["titulo"], t) >= UMBRAL_SIMILITUD for t in titulos_corpus if t)
        r["cita_propuesta"] = cita_apa(r["apellidos"], r["anio"])
    return resultados
