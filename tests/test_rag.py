import csv
import hashlib
from pathlib import Path

import numpy as np
import pytest
import yaml

from agente_arquitecturas.rag.indice import IndiceRAG, cargar_config_rag, construir_indice
from agente_arquitecturas.rag.ingesta import es_lista_de_referencias, fragmentar


class EmbeddingsFalsos:
    """Bolsa de palabras con hashing: determinista y sin servicios externos."""
    nombre = "falso/bow"

    def __init__(self):
        self.llamadas = 0

    def embeber(self, textos):
        self.llamadas += len(textos)
        m = np.zeros((len(textos), 64), dtype=np.float32)
        for i, t in enumerate(textos):
            for palabra in t.lower().split():
                m[i, int(hashlib.md5(palabra.strip(".,:;").encode()).hexdigest(), 16) % 64] += 1
        return m / np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-9)


def test_fragmentar_conserva_paginas_y_solapamiento():
    paginas = [(1, " ".join(f"Oración número {i} de la página uno." for i in range(12))),
               (2, " ".join(f"Oración número {i} de la página dos." for i in range(12)))]
    frags = fragmentar(paginas, tamano=300, solapamiento=80, minimo=50)
    assert frags[0][0] == 1 and frags[-1][1] == 2
    assert any(pi == 1 and pf == 2 for pi, pf, _ in frags)
    assert all(len(t) <= 300 for _, _, t in frags)
    ultima_oracion = frags[0][2].split(". ")[-1]
    primera_del_siguiente = frags[1][2].split(". ")[0] + "."
    assert ultima_oracion in frags[1][2]
    assert primera_del_siguiente in frags[0][2]


def test_detecta_listas_de_referencias_y_tablas_de_contenido():
    refs = "Smith, J. (2020). Title. doi:10/x. Doe et al. (2021). Other. https://x.org " * 5
    assert es_lista_de_referencias(refs, 6)
    indice = "1. Introduction .......... 3 2. Background .......... 7 3. Method .......... 12 References .......... 29"
    assert es_lista_de_referencias(indice, 6)
    numeradas = ("[101] A. Abu Rumman, L. Al-Abbadi, Structural equation modeling, Cogent 10 (2). "
                 "[102] R. Thanaraj, M. Beyer, What is data fabric design? [103] T. Priebe, S. Neumaier, Finding your way.")
    assert es_lista_de_referencias(numeradas, 6)
    # Una cita numérica aislada dentro de texto corrido no convierte el fragmento en lista de referencias.
    assert not es_lista_de_referencias("Data fabric relies on active metadata [36] and virtualization [22]. " * 3, 6)
    assert not es_lista_de_referencias("Data mesh distributes data ownership to business domains. " * 5, 6)


@pytest.fixture
def entorno(tmp_path):
    config_real, dir_real = cargar_config_rag()
    config = dict(config_real, directorio_corpus="corpus", directorio_indice="indice")
    dir_config = tmp_path / "config"
    dir_config.mkdir()
    (dir_config / "rag.yaml").write_text(yaml.safe_dump(config, allow_unicode=True), encoding="utf-8")
    (tmp_path / "corpus").mkdir()
    textos = {
        "mesh.pdf": [(1, "Data mesh assigns domain ownership of data products. Federated computational governance applies global policies. " * 6)],
        "lake.pdf": [(1, "A data lakehouse unifies storage for machine learning and BI workloads on open table formats. " * 15),
                     (2, "Smith (2020). doi x. Doe et al. (2021). https://a. Roe (2019). doi y. Poe et al. (2018). " * 6)],
    }
    for nombre in textos:
        (tmp_path / "corpus" / nombre).write_bytes(b"%PDF")
    with open(dir_config / "corpus.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["archivo", "cita", "anio", "titulo", "tipo_fuente", "estado_cita", "incluir"])
        w.writeheader()
        w.writerow({"archivo": "mesh.pdf", "cita": "Autor A (2024)", "anio": 2024, "estado_cita": "en_documento", "incluir": "si"})
        w.writerow({"archivo": "lake.pdf", "cita": "Autor B (2020)", "anio": 2020, "estado_cita": "no_citado", "incluir": "si"})
    return config, dir_config, (lambda ruta: textos[ruta.name])


def test_indice_recupera_filtra_cita_y_reutiliza_cache(entorno):
    config, dir_config, extractor = entorno
    emb = EmbeddingsFalsos()
    indice = construir_indice(config, dir_config, emb, extractor=extractor, progreso=lambda _: None)

    r = indice.buscar("domain ownership and federated governance", k=1)
    assert r[0].fragmento.cita == "Autor A (2024)"
    assert r[0].fragmento.paginas == "p. 1"
    assert not any(e.fragmento.es_referencias for e in indice.buscar("doi et al", k=10))
    assert {e.fragmento.cita for e in indice.buscar("data", k=10, arquitecturas=["LH"])} == {"Autor B (2020)"}
    assert {e.fragmento.cita for e in indice.buscar("data", k=10, anio_minimo=2023)} == {"Autor A (2024)"}
    assert {e.fragmento.cita for e in indice.buscar("data", k=10, solo_citadas=True)} == {"Autor A (2024)"}

    recargado = IndiceRAG.cargar(dir_config.parent / "indice", emb)
    assert [e.fragmento.id for e in recargado.buscar("lakehouse machine learning", k=3)] == \
           [e.fragmento.id for e in indice.buscar("lakehouse machine learning", k=3)]

    llamadas = emb.llamadas
    construir_indice(config, dir_config, emb, extractor=extractor, progreso=lambda _: None)
    assert emb.llamadas == llamadas  # todos los embeddings salieron de la caché


def test_rechaza_pdf_sin_catalogo_y_modelo_distinto(entorno):
    config, dir_config, extractor = entorno
    construir_indice(config, dir_config, EmbeddingsFalsos(), extractor=extractor, progreso=lambda _: None)
    otro = EmbeddingsFalsos()
    otro.nombre = "otro/modelo"
    with pytest.raises(ValueError, match="construido con"):
        IndiceRAG.cargar(dir_config.parent / "indice", otro)
    (dir_config.parent / "corpus" / "nuevo.pdf").write_bytes(b"%PDF")
    with pytest.raises(ValueError, match="nuevo.pdf"):
        construir_indice(config, dir_config, EmbeddingsFalsos(), extractor=extractor, progreso=lambda _: None)


def test_catalogo_real_cubre_el_corpus():
    config, dir_config = cargar_config_rag()
    corpus = (dir_config.parent / config["directorio_corpus"]).resolve()
    if not corpus.exists():
        pytest.skip("Corpus de artículos no disponible en esta máquina.")
    from agente_arquitecturas.rag.ingesta import cargar_catalogo, validar_catalogo
    sin_catalogo, sin_pdf = validar_catalogo(cargar_catalogo(dir_config / "corpus.csv"), corpus)
    assert sin_catalogo == [] and sin_pdf == []
