"""Grafo de recomendación con LangGraph (Sesión 4 del seminario).

    START ─┬─(ficha completa)──────────────────────────────► calcular
           └─(descripción)─► extraer ─► validar ─┬─(faltan datos)─► completar ─► validar
                                                  └─(completa)─────► calcular
    calcular ─► recuperar ─┬─(sin LLM)─► finalizar ─► END
                           └─► redactar ─► verificar ─┬─(problemas y quedan reintentos)─► redactar
                                                       └─► finalizar ─► END

- El enrutamiento es determinista (como el coordinador de `03_multiagente.py`): ningún LLM decide la ruta.
- `completar` pausa el grafo con `interrupt()` para pedir al usuario los datos que el texto no permitía determinar;
  requiere un checkpointer (MemorySaver) y un `thread_id`.
- `verificar` devuelve la explicación a `redactar` con observaciones concretas (autocorrección acotada).
"""

from __future__ import annotations

import time
import typing
from typing import Callable, Optional, TypedDict

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt
from pydantic import ValidationError

from ..caracterizacion.ficha import FichaCasoUso
from ..config import Configuracion
from ..motor import ResultadoEvaluacion, evaluar
from ..rag.indice import IndiceRAG
from .esquemas import CAMPOS_CARACTERIZACION, ExplicacionRecomendacion
from .flujo import (EvidenciaCitada, Informe, extraer_ficha, necesita_correccion, recuperar_evidencia,
                    redactar_explicacion, restituir_recomendacion, retroalimentacion_de, sumar_uso,
                    verificar_explicacion)
from .llm import nombre_modelo


class EstadoRecomendacion(TypedDict, total=False):
    descripcion: str
    id_caso: str
    nombre_caso: str
    valores: dict
    faltantes: list[str]
    ficha: FichaCasoUso
    resultado: ResultadoEvaluacion
    evidencias: list[EvidenciaCitada]
    explicacion: Optional[ExplicacionRecomendacion]
    verificacion: dict
    verificaciones: list[dict]
    intentos: int
    retroalimentacion: str
    uso_tokens: dict
    tiempos: dict
    informe: Informe


def opciones_de(campos: list[str]) -> dict[str, list[str] | str]:
    """Valores permitidos de cada campo de la ficha, para pedírselos al usuario."""
    opciones: dict[str, list[str] | str] = {}
    for campo in campos:
        anotacion = FichaCasoUso.model_fields[campo].annotation
        if typing.get_origin(anotacion) is typing.Literal:
            opciones[campo] = [str(v) for v in typing.get_args(anotacion)]
        else:
            opciones[campo] = "entero >= 1" if anotacion is int else str(anotacion)
    return opciones


def _con_tiempo(estado: EstadoRecomendacion, nombre: str, inicio: float) -> dict:
    return {**estado.get("tiempos", {}), nombre: estado.get("tiempos", {}).get(nombre, 0) + time.perf_counter() - inicio}


def construir_grafo(config: Configuracion, indice: IndiceRAG | None = None, config_rag: dict | None = None, llm=None,
                    verificar_fidelidad: bool = True, max_reintentos: int = 1, checkpointer=None,
                    extractor: Callable | None = None, redactor: Callable | None = None,
                    verificador: Callable | None = None):
    """Compila el grafo. `extractor`, `redactor` y `verificador` permiten sustituir los pasos con LLM (pruebas)."""
    usar_redaccion = llm is not None or (redactor is not None and verificador is not None)
    extractor = extractor or (lambda descripcion: extraer_ficha(descripcion, llm))
    redactor = redactor or (lambda ficha, resultado, evidencias, retro:
                            redactar_explicacion(ficha, resultado, evidencias, config, llm, retro))
    verificador = verificador or (lambda explicacion, resultado, evidencias:
                                  verificar_explicacion(explicacion, resultado, evidencias, config, llm, verificar_fidelidad))

    def nodo_extraer(estado: EstadoRecomendacion) -> dict:
        inicio = time.perf_counter()
        valores, faltantes, uso = extractor(estado["descripcion"])
        return {"valores": valores, "faltantes": faltantes, "uso_tokens": sumar_uso(estado.get("uso_tokens"), uso),
                "tiempos": _con_tiempo(estado, "extraccion_s", inicio)}

    def nodo_validar(estado: EstadoRecomendacion) -> dict:
        valores = dict(estado.get("valores", {}))
        faltantes = [c for c in CAMPOS_CARACTERIZACION if valores.get(c) in (None, "")]
        if faltantes:
            return {"faltantes": faltantes}
        datos = {"id": estado.get("id_caso", "caso"), "nombre": estado.get("nombre_caso") or estado.get("id_caso", "caso"),
                 "descripcion": estado.get("descripcion", ""), **valores}
        try:
            return {"ficha": FichaCasoUso.model_validate(datos), "faltantes": []}
        except ValidationError as e:
            # Valores inválidos (p. ej. una opción inexistente): se descartan y se vuelven a pedir.
            invalidos = sorted({str(err["loc"][0]) for err in e.errors() if err["loc"]} & set(CAMPOS_CARACTERIZACION))
            if not invalidos:
                raise
            return {"valores": {k: v for k, v in valores.items() if k not in invalidos}, "faltantes": invalidos}

    def nodo_completar(estado: EstadoRecomendacion) -> dict:
        respuesta = interrupt({"faltantes": estado["faltantes"], "valores": estado.get("valores", {}),
                               "opciones": opciones_de(estado["faltantes"])})
        return {"valores": {**estado.get("valores", {}), **(respuesta or {})}}

    def nodo_calcular(estado: EstadoRecomendacion) -> dict:
        inicio = time.perf_counter()
        resultado = evaluar(estado["ficha"], config)
        return {"resultado": resultado, "tiempos": _con_tiempo(estado, "motor_s", inicio)}

    def nodo_recuperar(estado: EstadoRecomendacion) -> dict:
        inicio = time.perf_counter()
        evidencias = []
        if indice is not None and config_rag is not None and estado["resultado"].ranking:
            evidencias = recuperar_evidencia(estado["resultado"], indice, config_rag)
        return {"evidencias": evidencias, "tiempos": _con_tiempo(estado, "rag_s", inicio)}

    def nodo_redactar(estado: EstadoRecomendacion) -> dict:
        inicio = time.perf_counter()
        explicacion, uso = redactor(estado["ficha"], estado["resultado"], estado.get("evidencias", []),
                                    estado.get("retroalimentacion", ""))
        return {"explicacion": explicacion, "intentos": estado.get("intentos", 0) + 1,
                "uso_tokens": sumar_uso(estado.get("uso_tokens"), uso), "tiempos": _con_tiempo(estado, "redaccion_s", inicio)}

    def nodo_verificar(estado: EstadoRecomendacion) -> dict:
        inicio = time.perf_counter()
        verificacion, uso = verificador(estado["explicacion"], estado["resultado"], estado.get("evidencias", []))
        verificacion = {**verificacion, "intento": estado.get("intentos", 1)}
        return {"verificacion": verificacion, "verificaciones": estado.get("verificaciones", []) + [verificacion],
                "retroalimentacion": retroalimentacion_de(verificacion) if necesita_correccion(verificacion) else "",
                "uso_tokens": sumar_uso(estado.get("uso_tokens"), uso), "tiempos": _con_tiempo(estado, "verificacion_s", inicio)}

    def nodo_finalizar(estado: EstadoRecomendacion) -> dict:
        explicacion = estado.get("explicacion")
        verificacion = estado.get("verificacion", {})
        if explicacion is not None:
            explicacion = restituir_recomendacion(explicacion, estado["resultado"], verificacion)
        verificaciones = estado.get("verificaciones", [])
        metadatos = {
            "tiempos": estado.get("tiempos", {}), "uso_tokens": estado.get("uso_tokens", {}),
            "modelo": nombre_modelo(llm) if llm is not None else ("sustituido" if explicacion else "sin LLM"),
            "flujo": "grafo", "intentos_redaccion": estado.get("intentos", 0),
            "autocorreccion": [{"intento": v.get("intento"), "requeria_correccion": necesita_correccion(v),
                                "no_respaldadas": (v.get("fidelidad") or {}).get("no_respaldada"),
                                "parciales": (v.get("fidelidad") or {}).get("parcial"),
                                "numeros_no_verificados": v.get("numeros_no_verificados")} for v in verificaciones],
        }
        informe = Informe(estado["resultado"], estado.get("evidencias", []), explicacion, verificacion, metadatos)
        return {"explicacion": explicacion, "informe": informe}

    def ruta_inicio(estado: EstadoRecomendacion) -> str:
        return "calcular" if estado.get("ficha") is not None else "extraer"

    def ruta_validacion(estado: EstadoRecomendacion) -> str:
        return "completar" if estado.get("faltantes") else "calcular"

    def ruta_tras_recuperar(estado: EstadoRecomendacion) -> str:
        return "redactar" if usar_redaccion and estado["resultado"].ranking else "finalizar"

    def ruta_tras_verificar(estado: EstadoRecomendacion) -> str:
        if necesita_correccion(estado["verificacion"]) and estado.get("intentos", 1) <= max_reintentos:
            return "redactar"
        return "finalizar"

    grafo = StateGraph(EstadoRecomendacion)
    for nombre, nodo in [("extraer", nodo_extraer), ("validar", nodo_validar), ("completar", nodo_completar),
                         ("calcular", nodo_calcular), ("recuperar", nodo_recuperar), ("redactar", nodo_redactar),
                         ("verificar", nodo_verificar), ("finalizar", nodo_finalizar)]:
        grafo.add_node(nombre, nodo)
    grafo.add_conditional_edges(START, ruta_inicio, {"calcular": "calcular", "extraer": "extraer"})
    grafo.add_edge("extraer", "validar")
    grafo.add_conditional_edges("validar", ruta_validacion, {"completar": "completar", "calcular": "calcular"})
    grafo.add_edge("completar", "validar")
    grafo.add_edge("calcular", "recuperar")
    grafo.add_conditional_edges("recuperar", ruta_tras_recuperar, {"redactar": "redactar", "finalizar": "finalizar"})
    grafo.add_edge("redactar", "verificar")
    grafo.add_conditional_edges("verificar", ruta_tras_verificar, {"redactar": "redactar", "finalizar": "finalizar"})
    grafo.add_edge("finalizar", END)
    return grafo.compile(checkpointer=checkpointer if checkpointer is not None else MemorySaver())
