import numpy as np
import pytest

from agente_arquitecturas.mcdm.sensibilidad import perturbar_peso
from agente_arquitecturas.mcdm.topsis import spearman, topsis


@pytest.mark.filterwarnings("ignore:Alternatives with indices")
@pytest.mark.parametrize("normalizacion", ["vector", "minmax"])
def test_coincide_con_pymcdm(normalizacion):
    pymcdm = pytest.importorskip("pymcdm")
    from pymcdm import normalizations

    funcion = normalizations.vector_normalization if normalizacion == "vector" else normalizations.minmax_normalization
    rng = np.random.default_rng(7)
    for _ in range(25):
        x = rng.integers(1, 6, size=(5, 6)).astype(float)
        w = rng.dirichlet(np.ones(6))
        tipos = np.array([1, 1, 1, -1, -1, 1])
        esperado = pymcdm.methods.TOPSIS(normalization_function=funcion)(x, w, tipos)
        np.testing.assert_allclose(topsis(x, w, tipos, normalizacion).cercania, esperado, atol=1e-10)


@pytest.mark.parametrize("normalizacion", ["vector", "minmax"])
def test_alternativa_dominante_y_dominada(normalizacion):
    x = np.array([[5, 1], [3, 3], [1, 5]], dtype=float)  # criterio 2 es de costo
    r = topsis(x, [0.5, 0.5], [1, -1], normalizacion)
    assert r.cercania[0] == pytest.approx(1.0)
    assert r.cercania[2] == pytest.approx(0.0)
    assert list(r.ranking) == [0, 1, 2]


def test_criterio_de_costo_invierte_preferencia():
    x = np.array([[2.0], [4.0]])
    assert topsis(x, [1.0], [1]).ranking[0] == 1
    assert topsis(x, [1.0], [-1]).ranking[0] == 0


def test_valida_pesos_y_valores():
    with pytest.raises(ValueError, match="sumar 1"):
        topsis([[1, 2], [2, 1]], [0.5, 0.6], [1, 1])
    with pytest.raises(ValueError, match="positivos"):
        topsis([[0, 2], [2, 1]], [0.5, 0.5], [1, 1])


def test_spearman_rankings_identicos_e_inversos():
    assert spearman(np.array([0, 1, 2]), np.array([0, 1, 2])) == pytest.approx(1.0)
    assert spearman(np.array([0, 1, 2]), np.array([2, 1, 0])) == pytest.approx(-1.0)


def test_perturbar_peso_conserva_suma_y_proporciones_del_resto():
    w = np.array([0.4, 0.3, 0.2, 0.1])
    p = perturbar_peso(w, 0, 0.2)
    assert p.sum() == pytest.approx(1.0)
    assert p[0] == pytest.approx(0.48)
    assert p[1] / p[2] == pytest.approx(1.5)
