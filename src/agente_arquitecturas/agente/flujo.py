"""Flujo de recomendación: ficha -> motor determinista -> evidencia RAG -> explicación LLM -> verificación."""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import Any

from langchain_core.prompts import ChatPromptTemplate

from ..caracterizacion.ficha import FichaCasoUso
from ..config import Configuracion
from ..motor import ResultadoEvaluacion, evaluar
from ..rag.indice import Evidencia, IndiceRAG
from .esquemas import CAMPOS_CARACTERIZACION, ExplicacionRecomendacion, FichaBorrador
from .llm import nombre_modelo

PROMPT_EXTRACCION = ChatPromptTemplate.from_messages([
    ("system",
     "Extrae las variables de caracterización de un caso de uso de inteligencia artificial a partir de su descripción. "
     "Usa exclusivamente los valores permitidos de cada campo. Si la descripción no permite determinar un campo con "
     "razonable certeza, déjalo en null: no lo inventes."),
    ("human", "{descripcion}"),
])

PROMPT_EXPLICACION = ChatPromptTemplate.from_messages([
    ("system",
     "Eres un asistente experto en arquitectura de datos. Explicas recomendaciones que YA calculó un motor AHP-TOPSIS "
     "determinista. Reglas obligatorias:\n"
     "1. La recomendación principal y la alternativa secundaria son las del ranking del motor; no las cambies.\n"
     "2. No inventes cifras: usa solo valores presentes en el resultado del motor.\n"
     "3. Toda afirmación apoyada en literatura debe ser de tipo evidencia_documental y citar entre 1 y 3 IDs E# de la "
     "lista de evidencia, solo los que respalden directamente esa afirmación. No cites IDs que no estén en la lista.\n"
     "4. Si no hay evidencia para una afirmación, márcala como inferencia.\n"
     "5. Menciona las alternativas excluidas y su motivo, la estabilidad del ranking y las advertencias.\n"
     "6. Las condiciones, riesgos y supuestos deben ser oraciones completas, distintas entre sí y específicas del caso.\n"
     "7. El sistema apoya la decisión; no sustituye el juicio de especialistas.\n"
     "8. Responde en español. Para recomendacion_principal y alternativa_secundaria usa el código (p. ej. LH)."),
    ("human", "Caso de uso:\n{caso}\n\nResultado del motor (JSON):\n{resultado}\n\nEvidencia recuperada:\n{evidencia}{retroalimentacion}"),
])


@dataclass
class EvidenciaCitada:
    id: str
    evidencia: Evidencia

    @property
    def referencia(self) -> str:
        return f"{self.evidencia.fragmento.cita}, {self.evidencia.fragmento.paginas}"


@dataclass
class Informe:
    resultado: ResultadoEvaluacion
    evidencias: list[EvidenciaCitada]
    explicacion: ExplicacionRecomendacion | None
    verificacion: dict
    metadatos: dict = field(default_factory=dict)

    def a_dict(self) -> dict:
        return {
            "resultado": self.resultado.a_dict(),
            "evidencias": [{"id": e.id, "referencia": e.referencia, **e.evidencia.a_dict()} for e in self.evidencias],
            "explicacion": self.explicacion.model_dump() if self.explicacion else None,
            "verificacion": self.verificacion,
            "metadatos": self.metadatos,
        }


def _invocar_estructurado(llm, esquema, prompt: ChatPromptTemplate, variables: dict) -> tuple[Any, dict]:
    """Invoca el LLM con salida estructurada y devuelve (objeto, uso de tokens)."""
    cadena = prompt | llm.with_structured_output(esquema, include_raw=True)
    salida = cadena.invoke(variables)
    if salida.get("parsing_error") or salida.get("parsed") is None:
        raise ValueError(f"El LLM no devolvió una salida válida para {esquema.__name__}: {salida.get('parsing_error')}")
    uso = getattr(salida.get("raw"), "usage_metadata", None) or {}
    return salida["parsed"], dict(uso)


def extraer_ficha(descripcion: str, llm) -> tuple[dict, list[str], dict]:
    """Devuelve (valores extraídos, campos faltantes, uso de tokens)."""
    borrador, uso = _invocar_estructurado(llm, FichaBorrador, PROMPT_EXTRACCION, {"descripcion": descripcion})
    valores = {k: v for k, v in borrador.model_dump().items() if v is not None}
    faltantes = [c for c in CAMPOS_CARACTERIZACION if c not in valores]
    return valores, faltantes, uso


def completar_ficha(valores: dict, id: str, nombre: str, descripcion: str = "") -> tuple[FichaCasoUso | None, list[str]]:
    faltantes = [c for c in CAMPOS_CARACTERIZACION if valores.get(c) is None]
    if faltantes:
        return None, faltantes
    datos = {"id": id, "nombre": nombre, "descripcion": descripcion, **valores}
    return FichaCasoUso.model_validate(datos), []


def recuperar_evidencia(resultado: ResultadoEvaluacion, indice: IndiceRAG, config_rag: dict,
                        n_alternativas: int = 2, n_criterios: int = 3, por_consulta: int = 2) -> list[EvidenciaCitada]:
    """Recupera evidencia para las mejores alternativas en los criterios de mayor peso."""
    consultas = config_rag["consultas_matriz"]
    criterios = sorted(resultado.pesos_globales, key=resultado.pesos_globales.get, reverse=True)[:n_criterios]
    vistas: dict[str, Evidencia] = {}
    for alt in resultado.ranking[:n_alternativas]:
        filtro = [alt] if alt in config_rag["etiquetas"]["arquitecturas"] else None
        for cri in criterios:
            consulta = f"{consultas['alternativas'][alt]}: {consultas['criterios'][cri]}"
            for ev in indice.buscar(consulta, k=por_consulta, arquitecturas=filtro):
                vistas.setdefault(ev.fragmento.id, ev)
    return [EvidenciaCitada(f"E{i}", ev) for i, ev in enumerate(vistas.values(), 1)]


def resumen_para_llm(resultado: ResultadoEvaluacion, config: Configuracion) -> dict:
    nombre = config.nombres_alternativas
    criterio = {c: config.info_criterios[c]["nombre"] for c in config.criterios}
    return {
        "ranking": [{"posicion": i, "codigo": a, "alternativa": nombre[a], "cercania_topsis": round(resultado.cercania_vector[a], 3)}
                    for i, a in enumerate(resultado.ranking, 1)],
        "recomendacion_principal": resultado.recomendacion,
        "alternativa_secundaria": resultado.alternativa_secundaria,
        "requisitos_del_caso_1a5": {f"{c} {criterio[c]}": n for c, n in resultado.perfil.niveles.items()},
        "capacidades_de_alternativas_1a5": {
            nombre[a]: {f"{c} {criterio[c]}": round(v, 2) for c, v in cap.items()}
            for a, cap in resultado.matriz_capacidades.items()},
        "nota_requisitos_vs_capacidades": ("requisitos_del_caso_1a5 es lo que exige el caso; "
                                           "capacidades_de_alternativas_1a5 es lo que cumple cada alternativa. "
                                           "Nunca atribuyas a una alternativa un requisito del caso."),
        "pesos_criterios": {f"{c} {criterio[c]}": round(w, 3) for c, w in
                            sorted(resultado.pesos_globales.items(), key=lambda x: -x[1])},
        "excluidas": {f"{a} {nombre[a]}": m for a, m in resultado.excluidas.items()},
        "estabilidad_primer_lugar_montecarlo": round(resultado.sensibilidad.get("estabilidad_montecarlo", 1.0), 3),
        "ranking_normalizacion_minmax": resultado.ranking_minmax,
        "advertencias": resultado.advertencias,
    }


def _texto_evidencia(evidencias: list[EvidenciaCitada], max_caracteres: int) -> str:
    if not evidencias:
        return "(sin evidencia recuperada)"
    return "\n\n".join(f"[{e.id}] {e.referencia}: {e.evidencia.fragmento.texto[:max_caracteres]}" for e in evidencias)


def valores_numericos(datos) -> list[float]:
    """Todos los números contenidos en una estructura JSON (dict/list anidados)."""
    valores: list[float] = []

    def recorrer(x):
        if isinstance(x, bool):
            return
        if isinstance(x, (int, float)):
            valores.append(float(x))
        elif isinstance(x, dict):
            for v in x.values():
                recorrer(v)
        elif isinstance(x, list):
            for v in x:
                recorrer(v)
    recorrer(datos)
    return valores


_NUMERO = re.compile(r"\b0[.,]\d{2,4}\b|\b\d{1,3}(?:[.,]\d+)?\s?%")


def _valor(token: str) -> tuple[float, bool]:
    es_porcentaje = token.strip().endswith("%")
    valor = float(token.rstrip("% ").replace(",", "."))
    return (valor / 100 if es_porcentaje else valor), es_porcentaje


def numeros_en_texto(texto: str) -> list[float]:
    """Decimales tipo 0.xxx y porcentajes presentes en un texto (p. ej. cifras reportadas por la literatura)."""
    return [_valor(t)[0] for t in _NUMERO.findall(texto)]


def numeros_no_verificados(texto: str, conocidos: list[float]) -> list[str]:
    """Decimales tipo 0.xxx y porcentajes del texto que no coinciden con ningún valor calculado o citado."""
    no_verificados = []
    for token in _NUMERO.findall(texto):
        valor, es_porcentaje = _valor(token)
        tolerancia = 0.006 if es_porcentaje else 0.0015
        if not any(abs(valor - k) <= tolerancia for k in conocidos):
            no_verificados.append(token.strip())
    return no_verificados


def _codigo_alternativa(valor: str | None, config: Configuracion) -> str | None:
    """Acepta el código (LH) o el nombre (Data Lakehouse) que devuelva el LLM."""
    if valor is None:
        return None
    v = valor.strip()
    if v in config.alternativas:
        return v
    por_nombre = {n.lower(): c for c, n in config.nombres_alternativas.items()}
    if v.lower() in por_nombre:
        return por_nombre[v.lower()]
    coincidencias = [c for c, n in config.nombres_alternativas.items() if n.lower().startswith(v.lower()) or v.lower() in n.lower()]
    return coincidencias[0] if len(coincidencias) == 1 else v


def verificar(explicacion: ExplicacionRecomendacion, resultado: ResultadoEvaluacion, evidencias: list[EvidenciaCitada],
              resumen: dict, config: Configuracion, max_fuentes_por_afirmacion: int = 3) -> dict:
    """Controles de fidelidad, trazabilidad y calidad formal sobre la explicación del LLM."""
    ids_validos = {e.id for e in evidencias}
    ids_citados = {f for a in explicacion.justificacion for f in a.fuentes}
    documentales = [a for a in explicacion.justificacion if a.tipo == "evidencia_documental"]
    documentales_con_fuente = [a for a in documentales
                               if a.fuentes and set(a.fuentes) <= ids_validos and len(a.fuentes) <= max_fuentes_por_afirmacion]

    textos = " ".join([explicacion.resumen_ejecutivo] + [a.texto for a in explicacion.justificacion])
    conocidos = valores_numericos(resumen) + [v for e in evidencias for v in numeros_en_texto(e.evidencia.fragmento.texto)]
    cifras_no_verificadas = numeros_no_verificados(textos, conocidos)

    listas = {"condiciones_adopcion": explicacion.condiciones_adopcion, "riesgos": explicacion.riesgos,
              "supuestos_y_limitaciones": explicacion.supuestos_y_limitaciones,
              "justificacion": [a.texto for a in explicacion.justificacion]}
    listas_deficientes = [nombre for nombre, items in listas.items()
                          if not items or len({i.strip().lower() for i in items}) < len(items)
                          or any(len(i.split()) < 4 for i in items)]

    return {
        "recomendacion_coincide": _codigo_alternativa(explicacion.recomendacion_principal, config) == resultado.recomendacion,
        "secundaria_coincide": _codigo_alternativa(explicacion.alternativa_secundaria, config) == resultado.alternativa_secundaria,
        "ids_citados_invalidos": sorted(ids_citados - ids_validos),
        "afirmaciones": len(explicacion.justificacion),
        "afirmaciones_documentales": len(documentales),
        "afirmaciones_con_exceso_de_fuentes": sum(len(a.fuentes) > max_fuentes_por_afirmacion for a in explicacion.justificacion),
        "trazabilidad_documental": (len(documentales_con_fuente) / len(documentales)) if documentales else None,
        "evidencias_recuperadas": len(evidencias),
        "evidencias_usadas": len(ids_citados & ids_validos),
        "numeros_no_verificados": cifras_no_verificadas,
        "listas_deficientes": listas_deficientes,
    }


def sumar_uso(*usos: dict) -> dict:
    total: dict = {}
    for uso in usos:
        for k, v in (uso or {}).items():
            if isinstance(v, (int, float)):
                total[k] = total.get(k, 0) + v
    return total


def redactar_explicacion(ficha: FichaCasoUso, resultado: ResultadoEvaluacion, evidencias: list[EvidenciaCitada],
                         config: Configuracion, llm, retroalimentacion: str = "",
                         max_caracteres_evidencia: int = 700) -> tuple[ExplicacionRecomendacion, dict]:
    """Redacción con LLM. `retroalimentacion` contiene las observaciones del verificador sobre la versión anterior."""
    resumen = resumen_para_llm(resultado, config)
    return _invocar_estructurado(llm, ExplicacionRecomendacion, PROMPT_EXPLICACION, {
        "caso": f"{ficha.nombre}. {ficha.descripcion}",
        "resultado": json.dumps(resumen, ensure_ascii=False, indent=1),
        "evidencia": _texto_evidencia(evidencias, max_caracteres_evidencia),
        "retroalimentacion": (f"\n\nObservaciones del verificador sobre tu versión anterior. Corrígelas: elimina o "
                              f"reformula las afirmaciones señaladas, o márcalas como inferencia si no hay evidencia:\n"
                              f"{retroalimentacion}") if retroalimentacion else "",
    })


def verificar_explicacion(explicacion: ExplicacionRecomendacion, resultado: ResultadoEvaluacion,
                          evidencias: list[EvidenciaCitada], config: Configuracion, llm=None,
                          verificar_fidelidad: bool = True, max_caracteres_evidencia: int = 700) -> tuple[dict, dict]:
    """Controles deterministas y, si hay LLM, verificación de fidelidad de las citas."""
    verificacion = verificar(explicacion, resultado, evidencias, resumen_para_llm(resultado, config), config)
    uso: dict = {}
    if verificar_fidelidad and llm is not None:
        from .fidelidad import evaluar_fidelidad

        por_id = {e.id: e for e in evidencias}
        documentales = [a for a in explicacion.justificacion if a.tipo == "evidencia_documental" and a.fuentes]
        citados = sorted({f for a in documentales for f in a.fuentes if f in por_id}, key=lambda x: int(x[1:]))
        texto = "\n".join(f"- {a.texto} [{', '.join(a.fuentes)}]" for a in documentales)
        fragmentos = {i: f"{por_id[i].referencia}: {por_id[i].evidencia.fragmento.texto[:max_caracteres_evidencia]}"
                      for i in citados}
        verificacion["fidelidad"], uso = evaluar_fidelidad(llm, texto, fragmentos)
    return verificacion, uso


def necesita_correccion(verificacion: dict) -> bool:
    fidelidad = verificacion.get("fidelidad") or {}
    return bool(not verificacion.get("recomendacion_coincide", True)
                or verificacion.get("ids_citados_invalidos")
                or verificacion.get("afirmaciones_con_exceso_de_fuentes")
                or verificacion.get("numeros_no_verificados")
                or verificacion.get("listas_deficientes")
                or fidelidad.get("no_respaldada"))


def retroalimentacion_de(verificacion: dict) -> str:
    """Traduce los hallazgos del verificador en instrucciones para la siguiente redacción."""
    lineas = []
    if not verificacion.get("recomendacion_coincide", True):
        lineas.append("- La recomendación principal no coincide con el primer lugar del ranking del motor.")
    if verificacion.get("ids_citados_invalidos"):
        lineas.append(f"- Citaste IDs inexistentes: {', '.join(verificacion['ids_citados_invalidos'])}.")
    if verificacion.get("afirmaciones_con_exceso_de_fuentes"):
        lineas.append("- Hay afirmaciones con más de 3 fuentes; cita solo las que la respaldan directamente.")
    if verificacion.get("numeros_no_verificados"):
        lineas.append(f"- Cifras que no aparecen en el cálculo ni en la evidencia: {', '.join(verificacion['numeros_no_verificados'])}.")
    if verificacion.get("listas_deficientes"):
        lineas.append(f"- Listas vacías, repetidas o con elementos sin contenido: {', '.join(verificacion['listas_deficientes'])}.")
    for j in (verificacion.get("fidelidad") or {}).get("juicios", []):
        if j["veredicto"] != "respaldada":
            lineas.append(f"- Afirmación {j['veredicto'].replace('_', ' ')} por {j['fuente']}: \"{j['afirmacion']}\". {j['motivo']}")
    return "\n".join(lineas)


def restituir_recomendacion(explicacion: ExplicacionRecomendacion, resultado: ResultadoEvaluacion,
                            verificacion: dict) -> ExplicacionRecomendacion:
    """El LLM no puede alterar el cálculo: si cambió la recomendación, se restituye la del motor."""
    if verificacion.get("recomendacion_coincide", True) and verificacion.get("secundaria_coincide", True):
        return explicacion
    return explicacion.model_copy(update={"recomendacion_principal": resultado.recomendacion,
                                          "alternativa_secundaria": resultado.alternativa_secundaria})


def recomendar(ficha: FichaCasoUso, config: Configuracion, indice: IndiceRAG | None, config_rag: dict | None,
               llm=None, max_caracteres_evidencia: int = 700, verificar_fidelidad: bool = True) -> Informe:
    """Cadena lineal (sin autocorrección): motor -> evidencia -> redacción -> verificación.
    El grafo de `grafo.py` agrega la pausa para completar datos y el ciclo de autocorrección."""
    tiempos: dict[str, float] = {}
    t = time.perf_counter()
    resultado = evaluar(ficha, config)
    tiempos["motor_s"] = time.perf_counter() - t

    evidencias: list[EvidenciaCitada] = []
    if indice is not None and config_rag is not None and resultado.ranking:
        t = time.perf_counter()
        evidencias = recuperar_evidencia(resultado, indice, config_rag)
        tiempos["rag_s"] = time.perf_counter() - t

    metadatos: dict = {"tiempos": tiempos}
    if llm is None or not resultado.ranking:
        return Informe(resultado, evidencias, None, {}, metadatos)

    t = time.perf_counter()
    explicacion, uso = redactar_explicacion(ficha, resultado, evidencias, config, llm,
                                            max_caracteres_evidencia=max_caracteres_evidencia)
    tiempos["llm_s"] = time.perf_counter() - t
    t = time.perf_counter()
    verificacion, uso_fidelidad = verificar_explicacion(explicacion, resultado, evidencias, config, llm,
                                                        verificar_fidelidad, max_caracteres_evidencia)
    tiempos["verificacion_s"] = time.perf_counter() - t
    explicacion = restituir_recomendacion(explicacion, resultado, verificacion)
    metadatos.update({"modelo": nombre_modelo(llm), "uso_tokens": uso, "uso_tokens_fidelidad": uso_fidelidad})
    return Informe(resultado, evidencias, explicacion, verificacion, metadatos)
