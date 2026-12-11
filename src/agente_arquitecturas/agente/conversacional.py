"""Agente conversacional (patrón ReAct con create_agent) para preguntas de seguimiento sobre una recomendación.

A diferencia de `recomendar` (cadena con pasos fijos), aquí el LLM decide qué herramientas usar. Para mantener la
auditabilidad: la respuesta es estructurada (texto + fuentes), las iteraciones están limitadas, se registran las
llamadas a herramientas y se verifica que las fuentes y cifras provengan de lo que devolvieron las herramientas.
"""

from __future__ import annotations

import json
import os
import re
import time
import unicodedata
import uuid
from dataclasses import dataclass, field
from typing import Optional

from langchain.agents import create_agent
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.errors import GraphRecursionError

from ..caracterizacion.ficha import FichaCasoUso
from ..config import Configuracion
from ..motor import comparar_alternativas as comparar
from ..motor import evaluar
from ..rag.indice import IndiceRAG
from .esquemas import CAMPOS_CARACTERIZACION, FuenteCitada, RespuestaConversacional
from .flujo import numeros_en_texto, numeros_no_verificados, resumen_para_llm, valores_numericos

PROMPT_SISTEMA = (
    "Eres un asistente de arquitectura de datos que responde preguntas sobre una recomendación calculada por un motor "
    "AHP-TOPSIS. Usa las herramientas: consulta el resultado vigente antes de responder; para preguntas de tipo "
    "'¿por qué A está por encima de B?' usa SIEMPRE 'comparar_alternativas' y basa la explicación en los criterios de "
    "mayor contribución que devuelve, sin atribuir el resultado a otros factores; usa 'simular_cambios' para preguntas "
    "'¿qué pasaría si...?' y 'buscar_evidencia' para respaldar afirmaciones con la literatura. "
    "Distingue los pesos de los criterios de los valores de las alternativas. Nunca inventes puntajes ni rankings: "
    "provienen solo de las herramientas. Al explicar qué cumple una alternativa, usa solo "
    "'capacidades_de_alternativas_1a5'; al explicar lo que exige el caso, usa 'requisitos_del_caso_1a5'. Nunca "
    "atribuyas a una alternativa un requisito del caso ni al revés. Cuando cites literatura, escribe la 'cita' y las 'paginas' exactamente como "
    "las devolvió buscar_evidencia. Si el usuario saluda o pregunta por tu nombre o tu función, responde brevemente: "
    "te llamas ArquiDatos y eres un asistente de arquitectura de datos para este caso; no uses herramientas para eso. "
    "Puedes complementar con conocimiento general de arquitectura de datos, pero marca cada afirmación según su origen: "
    "[motor] si sale de las herramientas del caso, [corpus] si sale de buscar_evidencia, y [conocimiento general, "
    "verificar] en cualquier otro caso. El conocimiento general no puede contener cifras, pesos ni puntajes, no puede "
    "cambiar ni contradecir el ranking del motor, y debe ser coherente con los parámetros del caso (por ejemplo, no "
    "recomiendes procesamiento en tiempo real si la latencia requerida es batch). No cites fuentes que no hayan sido "
    "devueltas por buscar_evidencia. Solo entrecomilla un texto si aparece literalmente en el fragmento devuelto; si "
    "no, parafrasea sin comillas. Atribuye cada cita a la fuente y página donde aparece realmente. No incluyas marcas "
    "técnicas de herramientas en la respuesta. Responde en español."
)


def _normalizar(texto: str) -> str:
    return re.sub(r"\s+", "", texto).lower()


@dataclass
class RespuestaAgente:
    pregunta: str
    respuesta: str
    fuentes: list[dict]
    herramientas: list[dict]
    verificacion: dict
    tiempo_s: float
    uso_tokens: dict = field(default_factory=dict)
    id_sesion: str = ""
    turno: int = 0
    mensajes_memoria: int = 0

    def a_dict(self) -> dict:
        return dict(vars(self))


def ventana_de_memoria(historial: list, tipo: str, turnos: int) -> list:
    """Mensajes del historial que se envían al LLM. 'buffer': todos; 'window': los últimos `turnos` pares
    pregunta-respuesta (se recorta por pares para no empezar la conversación con una respuesta huérfana)."""
    if tipo == "buffer":
        return list(historial)
    if tipo != "window":
        raise ValueError(f"MEMORY_TYPE no soportado: {tipo!r} (use 'buffer' o 'window').")
    return list(historial[-2 * turnos:]) if turnos > 0 else []


def registrar_herramientas(mensajes: list) -> list[dict]:
    """Extrae del intercambio las llamadas a herramientas con sus argumentos y resultados."""
    resultados = {m.tool_call_id: m.content for m in mensajes if isinstance(m, ToolMessage)}
    llamadas = []
    for m in mensajes:
        if isinstance(m, AIMessage):
            for llamada in m.tool_calls:
                llamadas.append({"herramienta": llamada["name"], "argumentos": llamada["args"],
                                 "resultado": resultados.get(llamada["id"], "")})
    return llamadas


def citas_textuales_no_verificadas(texto: str, textos_fuente: list[str], minimo: int = 25) -> list[str]:
    """Fragmentos entrecomillados (largos) que no aparecen literalmente en los fragmentos recuperados."""
    fuente = _normalizar_espacios(" ".join(textos_fuente))
    citas = re.findall(r"[\"“]([^\"“”]+)[\"”]", texto)
    return [c for c in citas if len(c) >= minimo and _normalizar_espacios(c) not in fuente]


def _normalizar_espacios(texto: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", texto)).strip().lower()


_CODIGO_CRITERIO = re.compile(r"\bC(\d{1,2})\b")
_CIFRA_NIVEL = re.compile(r"(?<![\w.,])([1-5](?:[.,]\d+)?)(?![\w%]|[.,]\d)")


def atribuciones_no_coherentes(texto: str, requisitos: dict[str, float], capacidades: dict[str, dict[str, float]],
                               alias: dict[str, str]) -> list[str]:
    """Frases que mencionan una alternativa y un único criterio con una cifra distinta a la capacidad de esa alternativa.

    requisitos: {criterio: nivel exigido por el caso}; capacidades: {alternativa: {criterio: capacidad}};
    alias: {texto que nombra la alternativa: código de la alternativa}. Solo se revisan frases con una alternativa y
    un criterio, para no marcar comparaciones ambiguas.
    """
    hallazgos = []
    for frase in re.split(r"[.;\n|]", texto):
        criterios = {f"C{d}" for d in _CODIGO_CRITERIO.findall(frase)}
        alternativas = {codigo for nombre, codigo in alias.items()
                        if re.search(rf"(?<!\w){re.escape(nombre)}(?!\w)", frase, flags=re.IGNORECASE)}
        if len(criterios) != 1 or len(alternativas) != 1:
            continue
        if re.search(r"\b(caso|exige|exigid|requisit|requerid|nivel)", frase, flags=re.IGNORECASE):
            continue  # la frase contrasta explícitamente con el requisito del caso
        (criterio,), (alternativa,) = criterios, alternativas
        capacidad = capacidades.get(alternativa, {}).get(criterio)
        if capacidad is None:
            continue
        for cifra in _CIFRA_NIVEL.findall(_CODIGO_CRITERIO.sub(" ", frase)):
            valor = float(cifra.replace(",", "."))
            if abs(valor - capacidad) > 0.005:
                exigido = requisitos.get(criterio)
                motivo = "coincide con el requisito del caso" if exigido is not None and abs(valor - exigido) <= 0.005 \
                    else "no coincide con su capacidad"
                hallazgos.append(f"{alternativa} {criterio} = {cifra} ({motivo}; capacidad {capacidad:g})")
    return hallazgos


def verificar_respuesta(respuesta: RespuestaConversacional, fuentes_recuperadas: set[tuple[str, str]],
                        valores_conocidos: list[float], textos_fuente: list[str] | None = None,
                        atribuciones: dict | None = None) -> dict:
    """Fuentes citadas que no fueron recuperadas, cifras que no provienen de las herramientas, citas textuales no
    verificadas y atribuciones de capacidad/requisito incoherentes."""
    no_recuperadas = [f"{f.cita}, {f.paginas}" for f in respuesta.fuentes
                      if (_normalizar(f.cita), _normalizar(f.paginas)) not in fuentes_recuperadas]
    atrib = atribuciones or {}
    return {"fuentes_citadas": len(respuesta.fuentes), "fuentes_no_recuperadas": no_recuperadas,
            "numeros_no_verificados": numeros_no_verificados(respuesta.respuesta, valores_conocidos),
            "citas_textuales_no_verificadas": citas_textuales_no_verificadas(respuesta.respuesta, textos_fuente or []),
            "atribuciones_no_coherentes": atribuciones_no_coherentes(respuesta.respuesta, atrib.get("requisitos", {}),
                                                                    atrib.get("capacidades", {}),
                                                                    atrib.get("alias", {})) if atribuciones else []}


class SesionAgente:
    def __init__(self, ficha: FichaCasoUso, config: Configuracion, indice: IndiceRAG | None, llm,
                 limite_recursion: int | None = None, verificar_fidelidad: bool = True, id_sesion: str | None = None,
                 tipo_memoria: str | None = None, turnos_memoria: int | None = None):
        self.ficha, self.config, self.indice, self.llm = ficha, config, indice, llm
        self.verificar_fidelidad = verificar_fidelidad
        # El identificador agrupa en la bitácora los turnos de una conversación (usuario, experto o escenario).
        self.id_sesion = id_sesion or f"{ficha.id}-{uuid.uuid4().hex[:8]}"
        self.tipo_memoria = (tipo_memoria or os.getenv("MEMORY_TYPE", "buffer")).lower()
        self.turnos_memoria = turnos_memoria if turnos_memoria is not None else int(os.getenv("MEMORY_WINDOW_SIZE", "3"))
        ventana_de_memoria([], self.tipo_memoria, self.turnos_memoria)  # valida la configuración
        self.turno = 0
        self.resultado = evaluar(ficha, config)
        # Cada llamada a herramienta consume dos pasos del grafo (modelo + herramienta).
        self.limite_recursion = limite_recursion or int(os.getenv("AGENT_RECURSION_LIMIT", "12"))
        self.agente = create_agent(model=llm, tools=self._herramientas(), system_prompt=PROMPT_SISTEMA)
        self.historial: list = []
        self.fuentes_recuperadas: set[tuple[str, str]] = set()
        self.fuentes_por_clave: dict[tuple[str, str], FuenteCitada] = {}
        self.textos_fuente: dict[tuple[str, str], tuple[str, str]] = {}

    def _herramientas(self):
        sesion = self

        @tool
        def consultar_resultado() -> str:
            """Devuelve el resultado vigente del motor: ranking, cercanías, pesos, perfil, exclusiones y estabilidad."""
            return json.dumps({"caso": sesion.ficha.model_dump(include={"nombre", "descripcion", *CAMPOS_CARACTERIZACION}),
                               **resumen_para_llm(sesion.resultado, sesion.config)}, ensure_ascii=False)

        def _simular_cambios(cambios_json: str) -> str:
            try:
                cambios = json.loads(cambios_json)
                ficha = FichaCasoUso.model_validate({**sesion.ficha.model_dump(), **cambios})
            except Exception as e:  # el error se devuelve al LLM para que corrija la llamada
                return f"Cambios inválidos: {e}"
            nuevo = evaluar(ficha, sesion.config)
            return json.dumps({"cambios": cambios, "ranking_original": sesion.resultado.ranking,
                               **resumen_para_llm(nuevo, sesion.config)}, ensure_ascii=False)

        _simular_cambios.__doc__ = (
            "Recalcula el ranking cambiando variables de la ficha, sin modificar el caso original. Recibe un JSON con "
            "variables y nuevos valores, p. ej. {\"restriccion_presupuesto\": \"alta\", \"num_dominios\": 6}. "
            "Variables válidas: " + ", ".join(CAMPOS_CARACTERIZACION))
        simular_cambios = tool("simular_cambios")(_simular_cambios)

        @tool
        def buscar_evidencia(consulta: str, arquitectura: Optional[str] = None) -> str:
            """Busca fragmentos de la literatura del proyecto. 'consulta' en lenguaje natural; 'arquitectura' opcional
            para filtrar: DW (Data Warehouse), LH (Lakehouse), DM (Data Mesh), DF (Data Fabric), DL (Data Lake)."""
            if sesion.indice is None:
                return "La base de conocimiento no está disponible."
            resultados = sesion.indice.buscar(consulta, k=4, arquitecturas=[arquitectura] if arquitectura else None)
            if not resultados:
                return "Sin resultados."
            return json.dumps([{"cita": e.fragmento.cita, "paginas": e.fragmento.paginas, "texto": e.fragmento.texto[:700]}
                               for e in resultados], ensure_ascii=False)

        @tool
        def comparar_alternativas(alternativa_a: str, alternativa_b: str) -> str:
            """Explica por qué una alternativa queda por encima de otra: contribución de cada criterio a la diferencia
            en TOPSIS, ordenada por impacto. Acepta códigos (DW, LH, DM, DF, HY) o nombres (p. ej. 'Data Fabric')."""
            from .flujo import _codigo_alternativa

            a = _codigo_alternativa(alternativa_a, sesion.config) or alternativa_a
            b = _codigo_alternativa(alternativa_b, sesion.config) or alternativa_b
            return json.dumps(comparar(sesion.resultado, sesion.config, a.upper(), b.upper()), ensure_ascii=False)

        return [consultar_resultado, comparar_alternativas, simular_cambios, buscar_evidencia]

    def _invocar_con_reintento(self, entrada: list) -> dict:
        # Groq (gpt-oss-120b) ocasionalmente invoca una herramienta inexistente (tool_use_failed, HTTP 400).
        # Un reintento suele resolverlo; si vuelve a fallar, el error se propaga a la capa API.
        for intento in (1, 2):
            try:
                return self.agente.invoke({"messages": entrada}, config={"recursion_limit": self.limite_recursion})
            except Exception as e:
                if intento == 2 or "tool_use_failed" not in str(e):
                    raise

    def preguntar(self, pregunta: str) -> RespuestaAgente:
        inicio = time.perf_counter()
        self.turno += 1
        memoria = ventana_de_memoria(self.historial, self.tipo_memoria, self.turnos_memoria)
        entrada = memoria + [HumanMessage(content=pregunta)]
        contexto = {"id_sesion": self.id_sesion, "turno": self.turno, "mensajes_memoria": len(memoria)}
        try:
            salida = self._invocar_con_reintento(entrada)
        except GraphRecursionError:
            texto = (f"No pude completar la respuesta dentro del límite de {self.limite_recursion} pasos. "
                     "Reformule la pregunta de forma más específica.")
            self.historial += [HumanMessage(content=pregunta), AIMessage(content=texto)]
            return RespuestaAgente(pregunta, texto, [], [], {"limite_alcanzado": True}, time.perf_counter() - inicio,
                                   **contexto)

        nuevos = salida["messages"][len(entrada):]
        herramientas = registrar_herramientas(nuevos)
        valores = valores_numericos(resumen_para_llm(self.resultado, self.config))
        for h in herramientas:
            try:
                datos = json.loads(h["resultado"])
            except (json.JSONDecodeError, TypeError):
                continue
            valores += valores_numericos(datos)
            if h["herramienta"] == "buscar_evidencia":
                for d in datos:
                    clave = (_normalizar(d["cita"]), _normalizar(d["paginas"]))
                    self.fuentes_recuperadas.add(clave)
                    self.fuentes_por_clave[clave] = FuenteCitada(cita=d["cita"], paginas=d["paginas"])
                    self.textos_fuente[clave] = (f"{d['cita']}, {d['paginas']}", d["texto"])
                    valores += numeros_en_texto(d["texto"])

        texto = str(salida["messages"][-1].content)
        # Sin salida estructurada (Groq no admite response_format junto con herramientas): se consideran fuentes
        # citadas las recuperadas por buscar_evidencia cuyo autor y año aparecen en la respuesta.
        texto_normalizado = _normalizar(texto)
        estructurada = RespuestaConversacional(
            respuesta=texto,
            fuentes=[f for clave, f in self.fuentes_por_clave.items() if clave[0] in texto_normalizado])
        alias = {nombre: codigo for codigo, nombre in self.config.nombres_alternativas.items()}
        alias.update({a: a for a in self.config.alternativas})
        atribuciones = {"requisitos": self.resultado.perfil.niveles, "capacidades": self.resultado.matriz_capacidades,
                        "alias": alias}
        verificacion = verificar_respuesta(estructurada, self.fuentes_recuperadas, valores,
                                           [t for _, t in self.textos_fuente.values()], atribuciones)
        verificacion["llamadas_herramientas"] = sum(h["herramienta"] != "RespuestaConversacional" for h in herramientas)
        if self.verificar_fidelidad and estructurada.fuentes:
            from .fidelidad import evaluar_fidelidad

            citadas = [self.textos_fuente[c] for c in
                       dict.fromkeys((_normalizar(f.cita), _normalizar(f.paginas)) for f in estructurada.fuentes)
                       if c in self.textos_fuente]
            verificacion["fidelidad"], _ = evaluar_fidelidad(self.llm, estructurada.respuesta, dict(citadas))

        uso: dict = {}
        for m in nuevos:
            for k, v in (getattr(m, "usage_metadata", None) or {}).items():
                if isinstance(v, int):
                    uso[k] = uso.get(k, 0) + v

        self.historial += [HumanMessage(content=pregunta), AIMessage(content=estructurada.respuesta)]
        return RespuestaAgente(pregunta, estructurada.respuesta, [f.model_dump() for f in estructurada.fuentes],
                               [h for h in herramientas if h["herramienta"] != "RespuestaConversacional"],
                               verificacion, time.perf_counter() - inicio, uso, **contexto)

    def reiniciar(self) -> None:
        self.historial.clear()
        self.fuentes_recuperadas.clear()
        self.textos_fuente.clear()
        self.fuentes_por_clave.clear()
        self.turno = 0
