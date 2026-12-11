"""Proceso Analítico Jerárquico (AHP) según Saaty (1980).

Incluye la construcción de matrices de comparación por pares, el cálculo de
pesos por vector propio principal, la razón de consistencia, la agregación de
juicios de varios expertos (media geométrica, AIJ) y la derivación de
comparaciones a partir de niveles de importancia del perfil del caso.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np

# Índice de consistencia aleatorio de Saaty (1980) para n = 1..10.
INDICE_ALEATORIO = {1: 0.0, 2: 0.0, 3: 0.58, 4: 0.90, 5: 1.12, 6: 1.24, 7: 1.32, 8: 1.41, 9: 1.45, 10: 1.49}


@dataclass(frozen=True)
class ResultadoAHP:
    pesos: np.ndarray
    lambda_max: float
    ci: float
    cr: float


def validar_matriz(matriz: np.ndarray, tolerancia: float = 1e-6) -> None:
    """Verifica que la matriz sea cuadrada, positiva, con diagonal 1 y recíproca."""
    a = np.asarray(matriz, dtype=float)
    if a.ndim != 2 or a.shape[0] != a.shape[1]:
        raise ValueError("La matriz de comparación debe ser cuadrada.")
    if np.any(a <= 0):
        raise ValueError("La matriz de comparación debe tener valores positivos.")
    if not np.allclose(np.diag(a), 1.0, atol=tolerancia):
        raise ValueError("La diagonal de la matriz de comparación debe ser 1.")
    if not np.allclose(a * a.T, 1.0, atol=tolerancia):
        raise ValueError("La matriz de comparación debe ser recíproca (a_ji = 1 / a_ij).")


def matriz_desde_comparaciones(elementos: Sequence[str], comparaciones: Iterable[Sequence]) -> np.ndarray:
    """Construye la matriz a partir de comparaciones [A, B, v] ("A es v veces más importante que B").

    Exige todas las comparaciones del triángulo superior, sin duplicados.
    """
    indice = {e: i for i, e in enumerate(elementos)}
    n = len(elementos)
    a = np.ones((n, n))
    vistos: set[frozenset] = set()
    for comparacion in comparaciones:
        if len(comparacion) != 3:
            raise ValueError(f"Comparación inválida {comparacion!r}; se espera [A, B, valor].")
        x, y, v = comparacion
        if x not in indice or y not in indice:
            raise ValueError(f"Comparación {comparacion!r} con elementos desconocidos; válidos: {list(elementos)}.")
        if x == y:
            raise ValueError(f"Comparación {comparacion!r} de un elemento consigo mismo.")
        v = float(v)
        if not (1 / 9 - 1e-9 <= v <= 9 + 1e-9):
            raise ValueError(f"Comparación {comparacion!r} fuera de la escala de Saaty [1/9, 9].")
        par = frozenset((x, y))
        if par in vistos:
            raise ValueError(f"Comparación duplicada entre {x} y {y}.")
        vistos.add(par)
        i, j = indice[x], indice[y]
        a[i, j] = v
        a[j, i] = 1.0 / v
    esperadas = n * (n - 1) // 2
    if len(vistos) != esperadas:
        faltan = [f"{elementos[i]}-{elementos[j]}" for i in range(n) for j in range(i + 1, n)
                  if frozenset((elementos[i], elementos[j])) not in vistos]
        raise ValueError(f"Faltan comparaciones por pares: {faltan}.")
    return a


def pesos_ahp(matriz: np.ndarray) -> ResultadoAHP:
    """Calcula pesos (vector propio principal), lambda_max, CI y CR."""
    a = np.asarray(matriz, dtype=float)
    validar_matriz(a)
    n = a.shape[0]
    if n == 1:
        return ResultadoAHP(np.array([1.0]), 1.0, 0.0, 0.0)
    if n not in INDICE_ALEATORIO:
        raise ValueError(f"AHP admite hasta 10 elementos por matriz; se recibieron {n}.")
    valores, vectores = np.linalg.eig(a)
    k = int(np.argmax(valores.real))
    w = np.abs(vectores[:, k].real)
    w = w / w.sum()
    lambda_max = float(np.mean((a @ w) / w))
    ci = max((lambda_max - n) / (n - 1), 0.0)
    ri = INDICE_ALEATORIO[n]
    cr = ci / ri if ri > 0 else 0.0
    return ResultadoAHP(w, lambda_max, ci, cr)


def agregar_juicios(matrices: Sequence[np.ndarray], pesos: Sequence[float] | None = None) -> np.ndarray:
    """Agrega matrices de varios expertos con media geométrica ponderada elemento a elemento (AIJ)."""
    if not matrices:
        raise ValueError("Se requiere al menos una matriz de juicios.")
    pila = np.stack([np.asarray(m, dtype=float) for m in matrices])
    w = np.ones(len(matrices)) if pesos is None else np.asarray(pesos, dtype=float)
    if np.any(w <= 0):
        raise ValueError("Los pesos de los expertos deben ser positivos.")
    w = w / w.sum()
    return np.exp(np.tensordot(w, np.log(pila), axes=1))


def matriz_desde_niveles(niveles: Sequence[float], base: float) -> np.ndarray:
    """Deriva comparaciones por pares a partir de niveles de importancia: a_ij = base^(l_i - l_j).

    La matriz resultante es perfectamente consistente (CR = 0) y sus pesos son proporcionales a base^l_i.
    """
    l = np.asarray(niveles, dtype=float)
    return np.power(base, l[:, None] - l[None, :])


def combinar_matrices(experto: np.ndarray, caso: np.ndarray, alfa: float) -> np.ndarray:
    """Combina juicio experto y perfil del caso: A = A_exp^(1-alfa) * A_caso^alfa (conserva la reciprocidad)."""
    if not 0.0 <= alfa <= 1.0:
        raise ValueError("alfa debe estar en [0, 1].")
    return np.power(experto, 1.0 - alfa) * np.power(caso, alfa)
