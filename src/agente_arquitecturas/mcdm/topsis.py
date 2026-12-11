"""TOPSIS (Hwang & Yoon, 1981) con normalización vectorial y lineal min-max.

Ofrecer dos normalizaciones permite contrastar el ranking, como en AHP-TOPSIS-2N
(Maêda et al., 2021).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Sequence

import numpy as np

Normalizacion = Literal["vector", "minmax"]
BENEFICIO = 1
COSTO = -1


@dataclass(frozen=True)
class ResultadoTOPSIS:
    cercania: np.ndarray
    distancia_ideal: np.ndarray
    distancia_anti_ideal: np.ndarray
    ranking: np.ndarray  # índices de alternativas de mejor a peor


def _validar(matriz: np.ndarray, pesos: np.ndarray, tipos: np.ndarray) -> None:
    if matriz.ndim != 2:
        raise ValueError("La matriz de decisión debe ser bidimensional (alternativas x criterios).")
    m = matriz.shape[1]
    if pesos.shape != (m,) or tipos.shape != (m,):
        raise ValueError("Pesos y tipos deben tener una entrada por criterio.")
    if np.any(pesos < 0) or not np.isclose(pesos.sum(), 1.0):
        raise ValueError("Los pesos deben ser no negativos y sumar 1.")
    if not np.all(np.isin(tipos, (BENEFICIO, COSTO))):
        raise ValueError("Los tipos deben ser 1 (beneficio) o -1 (costo).")
    if np.any(matriz <= 0):
        raise ValueError("La matriz de decisión debe tener valores positivos.")


def normalizar(matriz: np.ndarray, tipos: np.ndarray, metodo: Normalizacion) -> tuple[np.ndarray, np.ndarray]:
    """Devuelve la matriz normalizada y los tipos efectivos tras normalizar.

    La normalización min-max invierte los criterios de costo, de modo que todos pasan a ser de beneficio.
    Una columna constante no discrimina: se asigna 1 a todas las alternativas.
    """
    x = np.asarray(matriz, dtype=float)
    if metodo == "vector":
        return x / np.sqrt((x ** 2).sum(axis=0)), tipos.copy()
    if metodo == "minmax":
        minimo, maximo = x.min(axis=0), x.max(axis=0)
        rango = maximo - minimo
        constante = rango == 0
        rango_seguro = np.where(constante, 1.0, rango)
        n = np.where(tipos == BENEFICIO, (x - minimo) / rango_seguro, (maximo - x) / rango_seguro)
        n[:, constante] = 1.0
        return n, np.full_like(tipos, BENEFICIO)
    raise ValueError(f"Normalización desconocida: {metodo!r}.")


def topsis(matriz: Sequence[Sequence[float]], pesos: Sequence[float], tipos: Sequence[int],
           normalizacion: Normalizacion = "vector") -> ResultadoTOPSIS:
    x = np.asarray(matriz, dtype=float)
    w = np.asarray(pesos, dtype=float)
    t = np.asarray(tipos, dtype=int)
    _validar(x, w, t)
    n, t_efectivo = normalizar(x, t, normalizacion)
    v = n * w
    ideal = np.where(t_efectivo == BENEFICIO, v.max(axis=0), v.min(axis=0))
    anti_ideal = np.where(t_efectivo == BENEFICIO, v.min(axis=0), v.max(axis=0))
    d_pos = np.sqrt(((v - ideal) ** 2).sum(axis=1))
    d_neg = np.sqrt(((v - anti_ideal) ** 2).sum(axis=1))
    total = d_pos + d_neg
    # Si todas las alternativas son idénticas no hay discriminación: cercanía neutra 0.5.
    cercania = np.divide(d_neg, total, out=np.full_like(total, 0.5), where=total > 0)
    ranking = np.argsort(-cercania, kind="stable")
    return ResultadoTOPSIS(cercania, d_pos, d_neg, ranking)


def posiciones(ranking: np.ndarray) -> np.ndarray:
    """Convierte un ranking (índices de mejor a peor) en la posición 1..n de cada alternativa."""
    pos = np.empty(len(ranking), dtype=int)
    pos[ranking] = np.arange(1, len(ranking) + 1)
    return pos


def spearman(ranking_a: np.ndarray, ranking_b: np.ndarray) -> float:
    """Correlación de rangos de Spearman entre dos rankings sin empates."""
    n = len(ranking_a)
    if n < 2:
        return 1.0
    d = posiciones(ranking_a) - posiciones(ranking_b)
    return float(1 - 6 * np.sum(d ** 2) / (n * (n ** 2 - 1)))
