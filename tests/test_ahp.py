import numpy as np
import pytest

from agente_arquitecturas.mcdm import ahp


def test_matriz_consistente_recupera_pesos_con_cr_cero():
    pesos = np.array([0.5, 0.3, 0.15, 0.05])
    matriz = pesos[:, None] / pesos[None, :]
    r = ahp.pesos_ahp(matriz)
    np.testing.assert_allclose(r.pesos, pesos, atol=1e-9)
    assert r.lambda_max == pytest.approx(4.0)
    assert r.cr == pytest.approx(0.0, abs=1e-9)


def test_matriz_incoherente_supera_umbral_de_consistencia():
    # A > B, B > C pero C > A con intensidad máxima.
    matriz = np.array([[1, 9, 1 / 9], [1 / 9, 1, 9], [9, 1 / 9, 1]])
    assert ahp.pesos_ahp(matriz).cr > 0.10


def test_matriz_desde_comparaciones_exige_comparaciones_completas_y_en_escala():
    with pytest.raises(ValueError, match="Faltan comparaciones"):
        ahp.matriz_desde_comparaciones(["A", "B", "C"], [["A", "B", 2], ["A", "C", 3]])
    with pytest.raises(ValueError, match="escala de Saaty"):
        ahp.matriz_desde_comparaciones(["A", "B"], [["A", "B", 12]])
    with pytest.raises(ValueError, match="duplicada"):
        ahp.matriz_desde_comparaciones(["A", "B"], [["A", "B", 2], ["B", "A", 0.5]])


def test_matriz_no_reciproca_es_rechazada():
    with pytest.raises(ValueError, match="recíproca"):
        ahp.pesos_ahp(np.array([[1, 3], [3, 1]]))


def test_agregacion_geometrica_de_juicios_opuestos_da_indiferencia():
    a = ahp.matriz_desde_comparaciones(["X", "Y"], [["X", "Y", 3]])
    b = ahp.matriz_desde_comparaciones(["X", "Y"], [["X", "Y", 1 / 3]])
    np.testing.assert_allclose(ahp.agregar_juicios([a, b]), np.ones((2, 2)))


def test_matriz_desde_niveles_es_consistente_y_acotada_a_saaty():
    base = 9 ** 0.25
    r = ahp.pesos_ahp(ahp.matriz_desde_niveles([1, 3, 5], base))
    assert r.cr == pytest.approx(0.0, abs=1e-9)
    assert ahp.matriz_desde_niveles([1, 5], base)[1, 0] == pytest.approx(9.0)
    np.testing.assert_allclose(r.pesos, base ** np.array([1, 3, 5]) / (base ** np.array([1, 3, 5])).sum())


def test_combinar_con_alfa_extremos_devuelve_cada_fuente():
    experto = ahp.matriz_desde_comparaciones(["X", "Y"], [["X", "Y", 3]])
    caso = ahp.matriz_desde_niveles([1, 3], 9 ** 0.25)
    np.testing.assert_allclose(ahp.combinar_matrices(experto, caso, 0.0), experto)
    np.testing.assert_allclose(ahp.combinar_matrices(experto, caso, 1.0), caso)
    ahp.validar_matriz(ahp.combinar_matrices(experto, caso, 0.4))
