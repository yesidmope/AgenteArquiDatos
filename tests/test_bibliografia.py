import pytest

from agente_arquitecturas.bibliografia import cita_apa, comparar_con_catalogo, similitud, verificar_catalogo


def _registro(titulo, anio, apellidos, doi="10.1/x"):
    return {"titulo": titulo, "doi": doi, "anio": anio, "apellidos": apellidos, "revista": "Revista", "tipo": "journal-article",
            "citas": 10, "acceso_abierto": "", "fuente_api": "prueba"}


@pytest.mark.parametrize("apellidos,anio,esperado", [
    (["Wong"], 2023, "Wong (2023)"),
    (["Vijayan", "Kamthe"], 2025, "Vijayan & Kamthe (2025)"),
    (["Bode", "Kühl", "Kreuzberger"], 2024, "Bode et al. (2024)"),
    ([], None, "(autor por verificar) (s. f.)"),
])
def test_cita_apa(apellidos, anio, esperado):
    assert cita_apa(apellidos, anio) == esperado


def test_similitud_ignora_mayusculas_tildes_y_puntuacion():
    assert similitud("Data Mesh: A Systematic Gray Literature Review", "data mesh a systematic gray literature review") == 1.0
    assert similitud("Data mesh", "Quality assurance for machine learning") < 0.5


def test_detecta_discrepancia_de_edicion_y_autor():
    meta = {"archivo": "inmon.pdf", "cita": "Inmon (1992)", "anio": "1992", "titulo": "Building the data warehouse"}
    fila = comparar_con_catalogo(meta, [_registro("Unrelated title about cooking", 2020, ["Chef"]),
                                        _registro("Building the Data Warehouse", 2002, ["Inmon"])])
    assert fila["resultado"] == "coincide"
    assert fila["discrepancias"] == "año 1992 -> 2002"
    assert fila["cita_propuesta"] == "Inmon (2002)"

    meta_autor = {"archivo": "x.pdf", "cita": "(autor por verificar) (2002)", "anio": "2002",
                  "titulo": "Using Dublin Core to build a common data architecture"}
    fila = comparar_con_catalogo(meta_autor, [_registro("Using Dublin Core to Build a Common Data Architecture", 2002, ["Pérez"])])
    assert fila["discrepancias"] == "primer autor -> Pérez"


def test_sin_coincidencia_confiable_no_propone_cita():
    meta = {"archivo": "x.pdf", "cita": "Fischer et al. (s. f.)", "anio": "", "titulo": "Data mesh vs. data lake governance"}
    fila = comparar_con_catalogo(meta, [_registro("A survey of lake ecosystems", 2019, ["Lago"])])
    assert fila["resultado"] == "sin_coincidencia_confiable" and fila["cita_propuesta"] == ""


def test_acepta_anio_impreso_o_en_linea_y_apellido_sin_family():
    from agente_arquitecturas.bibliografia import _registro_crossref

    item = {"title": ["Data Mesh: A Systematic Gray Literature Review"], "DOI": "10.1145/3687301",
            "issued": {"date-parts": [[2024, 10, 7]]}, "published-print": {"date-parts": [[2025, 4]]},
            "author": [{"given": "Abel", "family": "Goedegebuure"}, {"name": "Balusamy Chinnappaiyan"}]}
    registro = _registro_crossref(item)
    assert registro["apellidos"] == ["Goedegebuure", "Chinnappaiyan"]
    con_nombre_completo = {**registro, "apellidos": ["Balusamy Chinnappaiyan"]}
    meta_c = {"archivo": "c.pdf", "cita": "Chinnappaiyan (2025)", "anio": "2024", "titulo": registro["titulo"]}
    assert "primer autor" not in comparar_con_catalogo(meta_c, [con_nombre_completo])["discrepancias"]
    meta = {"archivo": "g.pdf", "cita": "Goedegebuure et al. (2025)", "anio": "2025", "titulo": "Data mesh: A systematic gray literature review"}
    assert comparar_con_catalogo(meta, [registro])["discrepancias"] == ""
    assert comparar_con_catalogo({**meta, "anio": "2023"}, [registro])["discrepancias"] == "año 2023 -> 2024/2025"


def test_similitud_ignora_texto_entre_parentesis():
    assert similitud("The data warehouse toolkit (2nd ed.)", "The Data Warehouse Toolkit") == 1.0


def test_verificar_catalogo_continua_ante_errores_de_red():
    catalogo = {"a.pdf": {"cita": "A (2020)", "anio": "2020", "titulo": "Titulo A"},
                "b.pdf": {"cita": "B (2021)", "anio": "2021", "titulo": "Titulo B"}}

    def buscar(consulta):
        if consulta == "Titulo A":
            raise RuntimeError("timeout")
        return [_registro("Titulo B", 2021, ["B"])]

    filas = verificar_catalogo(catalogo, buscar, pausa_s=0, progreso=lambda _: None, buscar_respaldo=None)
    assert filas[0]["resultado"].startswith("error") and filas[1]["resultado"] == "coincide"


def test_usa_respaldo_cuando_la_fuente_principal_no_encuentra_el_preprint():
    catalogo = {"arxiv.pdf": {"cita": "Hoseini et al. (2026)", "anio": "2026",
                              "titulo": "Data architectures and their technical requirements (DATER)"}}
    filas = verificar_catalogo(
        catalogo, lambda _: [_registro("The General Data Protection Regulation", 2020, ["Otro"])], pausa_s=0,
        progreso=lambda _: None,
        buscar_respaldo=lambda _: [{**_registro("Data Architectures and their Technical Requirements (DATER)", 2026,
                                                ["Hoseini", "Quix", "Decker"]), "fuente_api": "openalex"}])
    assert filas[0]["resultado"] == "coincide" and filas[0]["fuente_api"] == "openalex"


def test_titulo_sin_subtitulo_coincide():
    assert similitud("The root causes of failure for artificial intelligence projects and how they can succeed",
                     "The Root Causes of Failure for Artificial Intelligence Projects and How They Can Succeed: "
                     "Avoiding the Anti-Patterns of AI") >= 0.95
