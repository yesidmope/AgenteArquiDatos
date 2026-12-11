"""Motor de recomendación: perfil -> pesos AHP -> exclusiones -> TOPSIS -> sensibilidad.

Todo el cálculo es determinista. El LLM del agente solo extraerá la ficha y explicará
este resultado; nunca modificará pesos, puntuaciones ni ranking.
"""

from __future__ import annotations

import operator
from dataclasses import dataclass, field

import numpy as np

from .caracterizacion.ficha import FichaCasoUso
from .caracterizacion.perfil import Perfil, generar_perfil
from .config import Configuracion
from .mcdm import ahp
from .mcdm.sensibilidad import analizar
from .mcdm.topsis import BENEFICIO, spearman, topsis

_OPERADORES = {
    "eq": operator.eq, "ne": operator.ne, "lt": operator.lt, "le": operator.le,
    "gt": operator.gt, "ge": operator.ge, "in": lambda a, b: a in b,
}


@dataclass
class MatrizAHP:
    nombre: str
    elementos: list[str]
    cr_experto: float
    cr_combinada: float
    pesos_experto: dict[str, float]
    pesos_combinados: dict[str, float]


@dataclass
class ResultadoEvaluacion:
    ficha: FichaCasoUso
    version_config: str
    alfa: float
    perfil: Perfil
    matrices_ahp: list[MatrizAHP]
    pesos_globales: dict[str, float]
    ajustes_aplicados: list[str]
    matriz_capacidades: dict[str, dict[str, float]]
    matriz_decision: dict[str, dict[str, float]]
    excluidas: dict[str, list[str]]
    cercania_vector: dict[str, float]
    cercania_minmax: dict[str, float]
    ranking: list[str]
    ranking_minmax: list[str]
    spearman_normalizaciones: float | None
    sensibilidad: dict
    advertencias: list[str] = field(default_factory=list)

    @property
    def recomendacion(self) -> str | None:
        return self.ranking[0] if self.ranking else None

    @property
    def alternativa_secundaria(self) -> str | None:
        return self.ranking[1] if len(self.ranking) > 1 else None

    def a_dict(self) -> dict:
        return {
            "ficha": self.ficha.model_dump(),
            "version_config": self.version_config,
            "alfa": self.alfa,
            "perfil": {"niveles": self.perfil.niveles, "origen": self.perfil.origen},
            "matrices_ahp": [vars(m) for m in self.matrices_ahp],
            "pesos_globales": self.pesos_globales,
            "ajustes_aplicados": self.ajustes_aplicados,
            "matriz_capacidades": self.matriz_capacidades,
            "matriz_decision": self.matriz_decision,
            "excluidas": self.excluidas,
            "cercania_vector": self.cercania_vector,
            "cercania_minmax": self.cercania_minmax,
            "ranking": self.ranking,
            "ranking_minmax": self.ranking_minmax,
            "recomendacion": self.recomendacion,
            "alternativa_secundaria": self.alternativa_secundaria,
            "spearman_normalizaciones": self.spearman_normalizaciones,
            "sensibilidad": self.sensibilidad,
            "advertencias": self.advertencias,
        }


def _matriz_experta(config: Configuracion, nombre: str, elementos: list[str]) -> np.ndarray:
    matrices, pesos = [], []
    for experto in config.expertos:
        juicios = experto["juicios"].get(nombre)
        if juicios is None:
            raise ValueError(f"El experto '{experto['id']}' no tiene juicios para '{nombre}'.")
        matrices.append(ahp.matriz_desde_comparaciones(elementos, juicios))
        pesos.append(float(experto.get("peso", 1.0)))
    return ahp.agregar_juicios(matrices, pesos)


def _resolver_ahp(config: Configuracion, nombre: str, elementos: list[str], niveles: list[float],
                  alfa: float, advertencias: list[str]) -> MatrizAHP:
    experta = _matriz_experta(config, nombre, elementos)
    caso = ahp.matriz_desde_niveles(niveles, float(config.parametros["base_escala_caso"]))
    r_exp = ahp.pesos_ahp(experta)
    r_comb = ahp.pesos_ahp(ahp.combinar_matrices(experta, caso, alfa))
    umbral = float(config.parametros["umbral_cr"])
    if r_exp.cr > umbral:
        advertencias.append(f"CR de la matriz experta '{nombre}' = {r_exp.cr:.3f} supera el umbral {umbral}.")
    if r_comb.cr > umbral:
        advertencias.append(f"CR de la matriz combinada '{nombre}' = {r_comb.cr:.3f} supera el umbral {umbral}.")
    return MatrizAHP(nombre, elementos, r_exp.cr, r_comb.cr,
                     dict(zip(elementos, map(float, r_exp.pesos))), dict(zip(elementos, map(float, r_comb.pesos))))


def calcular_pesos(config: Configuracion, perfil: Perfil, alfa: float,
                   advertencias: list[str]) -> tuple[dict[str, float], list[MatrizAHP]]:
    """AHP jerárquico: peso global = peso del grupo x peso local del criterio."""
    grupos = list(config.grupos)
    niveles_grupo = [float(np.mean([perfil.niveles[c] for c in config.grupos[g]["criterios"]])) for g in grupos]
    m_grupos = _resolver_ahp(config, "grupos", grupos, niveles_grupo, alfa, advertencias)
    matrices = [m_grupos]
    globales: dict[str, float] = {}
    for g in grupos:
        criterios = config.grupos[g]["criterios"]
        m = _resolver_ahp(config, g, criterios, [perfil.niveles[c] for c in criterios], alfa, advertencias)
        matrices.append(m)
        for c in criterios:
            globales[c] = m_grupos.pesos_combinados[g] * m.pesos_combinados[c]
    return {c: globales[c] for c in config.criterios}, matrices


def ajustar_matriz(config: Configuracion, ficha: FichaCasoUso) -> tuple[np.ndarray, list[str]]:
    matriz = config.matriz_base.copy()
    aplicados: list[str] = []
    for variable, por_valor in config.ajustes_matriz.items():
        valor = str(getattr(ficha, variable))
        for criterio, por_alt in ((por_valor or {}).get(valor) or {}).items():
            j = config.criterios.index(criterio)
            for alt, nuevo in por_alt.items():
                i = config.alternativas.index(alt)
                if matriz[i, j] != nuevo:
                    aplicados.append(f"{variable}={valor}: {alt}/{criterio} {matriz[i, j]:g} -> {nuevo}")
                matriz[i, j] = float(nuevo)
    return matriz, aplicados


def matriz_de_decision(config: Configuracion, perfil: Perfil, capacidades: np.ndarray) -> np.ndarray:
    """Aplica el ajuste requerimiento-capacidad a los criterios de beneficio."""
    modo = config.parametros.get("ajuste_requerimiento", "ninguno")
    if modo == "ninguno":
        return capacidades.copy()
    if modo != "saturado":
        raise ValueError(f"ajuste_requerimiento desconocido: {modo!r}.")
    requerido = np.array([perfil.niveles[c] for c in config.criterios])
    return np.where(config.tipos == BENEFICIO, np.minimum(capacidades, requerido), capacidades)


def aplicar_exclusiones(config: Configuracion, ficha: FichaCasoUso, perfil: Perfil,
                        matriz: np.ndarray) -> dict[str, list[str]]:
    excluidas: dict[str, list[str]] = {}
    critico = config.exclusion.get("requisito_critico")
    if critico:
        for j, c in enumerate(config.criterios):
            if perfil.niveles[c] < critico["nivel_perfil"]:
                continue
            for i, alt in enumerate(config.alternativas):
                valor = matriz[i, j]
                if config.tipos[j] == BENEFICIO and valor <= critico["capacidad_minima_beneficio"]:
                    motivo = f"Requisito crítico en {c} ({config.info_criterios[c]['nombre']}) con capacidad {valor:g}."
                elif config.tipos[j] != BENEFICIO and valor >= critico["capacidad_maxima_costo"]:
                    motivo = f"Restricción crítica en {c} ({config.info_criterios[c]['nombre']}) con costo {valor:g}."
                else:
                    continue
                excluidas.setdefault(alt, []).append(motivo)
    for regla in config.exclusion.get("reglas", []):
        if any(_OPERADORES[cond["op"]](getattr(ficha, cond["variable"]), cond["valor"]) for cond in regla["si_cualquiera"]):
            excluidas.setdefault(regla["alternativa"], []).append(f"{regla['id']}: {regla['motivo']} ({regla.get('fuentes', '')})")
    return excluidas


def comparar_alternativas(resultado: ResultadoEvaluacion, config: Configuracion, a: str, b: str) -> dict:
    """Explica por qué `a` y `b` quedan en ese orden: contribución de cada criterio en la matriz ponderada de TOPSIS.

    Usa la normalización vectorial sobre las alternativas viables. Una contribución positiva favorece a `a`.
    """
    for alt in (a, b):
        if alt not in config.alternativas:
            return {"error": f"Alternativa desconocida: {alt}. Válidas: {config.alternativas}"}
        if alt in resultado.excluidas:
            return {"alternativa_excluida": alt, "motivos": resultado.excluidas[alt]}
    viables = resultado.ranking
    x = np.array([[resultado.matriz_decision[alt][c] for c in config.criterios] for alt in viables])
    v = x / np.sqrt((x ** 2).sum(axis=0)) * np.array([resultado.pesos_globales[c] for c in config.criterios])
    ia, ib = viables.index(a), viables.index(b)
    signo = np.where(config.tipos == BENEFICIO, 1.0, -1.0)
    contribucion = (v[ia] - v[ib]) * signo
    filas = sorted(({"criterio": c, "nombre": config.info_criterios[c]["nombre"], "tipo": config.info_criterios[c]["tipo"],
                     "peso": round(resultado.pesos_globales[c], 3), "nivel_requerido": resultado.perfil.niveles[c],
                     f"valor_{a}": resultado.matriz_decision[a][c], f"valor_{b}": resultado.matriz_decision[b][c],
                     "contribucion": round(float(contribucion[j]), 4), "favorece_a": a if contribucion[j] > 0 else (b if contribucion[j] < 0 else "empate")}
                    for j, c in enumerate(config.criterios)), key=lambda f: -abs(f["contribucion"]))
    return {"cercania": {a: round(resultado.cercania_vector[a], 3), b: round(resultado.cercania_vector[b], 3)},
            "nota": "valor_* es la adecuación usada por TOPSIS: min(capacidad, nivel requerido) en criterios de beneficio; "
                    "en criterios de costo, un valor mayor es peor.",
            "criterios_por_impacto": filas}


def evaluar(ficha: FichaCasoUso, config: Configuracion, alfa: float | None = None,
            sensibilidad: bool = True) -> ResultadoEvaluacion:
    alfa = float(config.parametros["alfa_caso"] if alfa is None else alfa)
    advertencias: list[str] = []
    perfil = generar_perfil(ficha, config.caracterizacion, config.criterios, config.parametros["nivel_por_defecto"])
    pesos, matrices = calcular_pesos(config, perfil, alfa, advertencias)
    capacidades, ajustes = ajustar_matriz(config, ficha)
    excluidas = aplicar_exclusiones(config, ficha, perfil, capacidades)
    matriz = matriz_de_decision(config, perfil, capacidades)

    viables = [i for i, a in enumerate(config.alternativas) if a not in excluidas]
    nombres = [config.alternativas[i] for i in viables]
    w = np.array([pesos[c] for c in config.criterios])
    cercania_v: dict[str, float] = {}
    cercania_m: dict[str, float] = {}
    ranking: list[str] = []
    ranking_m: list[str] = []
    rho = None
    resumen_sens: dict = {}

    if not viables:
        advertencias.append("Todas las alternativas fueron excluidas; revise los requisitos críticos del caso.")
    else:
        x = matriz[viables]
        rv = topsis(x, w, config.tipos, "vector")
        rm = topsis(x, w, config.tipos, "minmax")
        cercania_v = dict(zip(nombres, map(float, rv.cercania)))
        cercania_m = dict(zip(nombres, map(float, rm.cercania)))
        ranking = [nombres[i] for i in rv.ranking]
        ranking_m = [nombres[i] for i in rm.ranking]
        if len(nombres) > 1:
            rho = spearman(rv.ranking, rm.ranking)
            if ranking[0] != ranking_m[0]:
                advertencias.append(f"La primera alternativa cambia según la normalización: {ranking[0]} (vector) vs {ranking_m[0]} (min-max).")
        if sensibilidad and len(nombres) > 1:
            p = config.parametros["sensibilidad"]
            s = analizar(x, w, config.tipos, config.criterios, p["deltas"], p["montecarlo_iteraciones"],
                         p["montecarlo_concentracion"], p["semilla"])
            resumen_sens = {
                "escenarios_oat": s.escenarios_oat,
                "cambios_top1_oat": [{**c, "nuevo_top1": nombres[c["nuevo_top1"]]} for c in s.cambios_oat],
                "frecuencia_top1_montecarlo": dict(zip(nombres, map(float, s.frecuencia_top1))),
                "estabilidad_montecarlo": s.estabilidad_montecarlo,
            }

    return ResultadoEvaluacion(
        ficha=ficha, version_config=config.version, alfa=alfa, perfil=perfil, matrices_ahp=matrices,
        pesos_globales=pesos, ajustes_aplicados=ajustes,
        matriz_capacidades={a: dict(zip(config.criterios, map(float, capacidades[i]))) for i, a in enumerate(config.alternativas)},
        matriz_decision={a: dict(zip(config.criterios, map(float, matriz[i]))) for i, a in enumerate(config.alternativas)},
        excluidas=excluidas, cercania_vector=cercania_v, cercania_minmax=cercania_m, ranking=ranking,
        ranking_minmax=ranking_m, spearman_normalizaciones=rho, sensibilidad=resumen_sens, advertencias=advertencias,
    )
