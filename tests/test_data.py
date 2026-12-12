"""Pruebas de ingesta, validación y preprocesamiento."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from sis_mlops.constants import PERIOD_COLUMN, SERIES_COLUMN
from sis_mlops.data.ingestion import DataIngestor, LocalParquetRepository, inspect_source, normalize_column_name
from sis_mlops.data.preprocessing import Preprocessor, strip_accents
from sis_mlops.data.synthetic import generate_source
from sis_mlops.data.validation import DataValidator
from sis_mlops.exceptions import DataSourceError, DataValidationError


def _ingest(config, folder):
    return DataIngestor(config, LocalParquetRepository(folder)).run()


def test_normalize_column_name():
    assert normalize_column_name("AÑO") == "ano"
    assert normalize_column_name(" Cod Ipress ") == "cod_ipress"


def test_ingesta_parquet_ignora_success_y_agrega_por_mes(config, source_dir):
    frame, report = _ingest(config, source_dir)
    assert "_SUCCESS.json" not in " ".join(report.files_read)
    assert report.rows_output < report.rows_read  # pre-agregación
    assert list(frame.columns) == [PERIOD_COLUMN, "region", "nivel_eess", "atenciones_mensual"]
    assert not frame.duplicated(subset=[PERIOD_COLUMN, "region", "nivel_eess"]).any()


def test_cubo_de_dimensiones_conserva_el_total_y_normaliza_texto(config, source_dir):
    config = config.model_copy(deep=True)
    config.data.ingestion.cube_dimensions = ["sexo", "desc_servicio", "columna_que_no_existe"]
    ingestor = DataIngestor(config, LocalParquetRepository(source_dir))
    monthly, _ = ingestor.run()
    cube = ingestor.cube

    assert set(cube["dimension"]) == {"sexo", "servicio"}  # la inexistente se omite sin fallar
    assert set(cube.loc[cube["dimension"] == "sexo", "valor"]) == {"MASCULINO", "FEMENINO"}
    assert "ANCASH" in set(cube["region"]) and "ÁNCASH" not in set(
        cube["region"]
    )  # mismo texto que el preprocesamiento
    for _, part in cube.groupby("dimension"):  # cada dimensión, sumada, reproduce el total de la serie mensual
        assert part["atenciones_mensual"].sum() == monthly["atenciones_mensual"].sum()


def test_sin_dimensiones_configuradas_no_hay_cubo(config, source_dir):
    config = config.model_copy(deep=True)
    config.data.ingestion.cube_dimensions = []
    ingestor = DataIngestor(config, LocalParquetRepository(source_dir))
    ingestor.run()
    assert ingestor.cube.empty


def test_ingesta_csv_zip_equivale_a_parquet(config, tmp_path):
    parquet_dir, zip_dir = tmp_path / "p", tmp_path / "z"
    generate_source(parquet_dir, start_year=2022, end_year=2023, regions=["LIMA"], seed=3, fmt="parquet")
    generate_source(zip_dir, start_year=2022, end_year=2023, regions=["LIMA"], seed=3, fmt="csv-zip")
    a, _ = _ingest(config, parquet_dir)
    b, _ = _ingest(config, zip_dir)
    pd.testing.assert_frame_equal(a, b)  # el CSV crudo (AÑO, MES...) se normaliza al mismo esquema


def test_ingesta_falla_con_mensaje_claro_si_faltan_columnas(config, tmp_path):
    (tmp_path / "a.csv").write_text("A,B\n1,2\n", encoding="utf-8")
    with pytest.raises(DataSourceError, match="inspect-source"):
        _ingest(config, tmp_path)


def test_inspect_source_muestra_esquema(config, source_dir):
    info = inspect_source(LocalParquetRepository(source_dir))
    assert "atenciones" in info["columnas_normalizadas"] and info["archivos"] >= 1


def test_validacion_aprueba_datos_limpios(config, source_dir):
    frame, _ = _ingest(config, source_dir)
    report = DataValidator(config).validate(frame)
    assert report.passed and report.stats["months"] == 96


def test_validacion_falla_con_objetivo_negativo(config, source_dir):
    frame, _ = _ingest(config, source_dir)
    frame.loc[0, "atenciones_mensual"] = -5
    with pytest.raises(DataValidationError) as error:
        DataValidator(config).validate(frame)
    assert any(c["check"] == "objetivo_no_negativo" and not c["ok"] for c in error.value.report["checks"])


def test_validacion_advierte_meses_faltantes_sin_fallar(config, source_dir):
    frame, _ = _ingest(config, source_dir)
    frame = frame[frame[PERIOD_COLUMN] != pd.Timestamp("2022-05-01")]
    report = DataValidator(config).validate(frame)
    gap = next(c for c in report.checks if c["check"] == "continuidad_temporal")
    assert not gap["ok"] and gap["severity"] == "warning" and report.passed


def test_strip_accents():
    assert strip_accents("ÁNCASH") == "ANCASH"


def test_preprocesamiento_normaliza_completa_y_recorta(config, source_dir):
    frame, _ = _ingest(config, source_dir)
    assert {"ÁNCASH", "ANCASH"} <= set(frame["region"])  # la fuente trae ambas variantes
    # un hueco de 2 meses y un pico absurdo
    mask = (
        (frame["region"] == "PIURA")
        & (frame["nivel_eess"] == "I")
        & frame[PERIOD_COLUMN].isin(pd.to_datetime(["2023-03-01", "2023-04-01"]))
    )
    frame = frame[~mask].copy()
    spike = (frame["region"] == "LIMA") & (frame["nivel_eess"] == "I") & (frame[PERIOD_COLUMN] == "2023-06-01")
    frame.loc[spike, "atenciones_mensual"] *= 100

    clean, report = Preprocessor(config).run(frame)
    assert "ÁNCASH" not in set(clean["region"]) and "ANCASH" in set(clean["region"])
    assert report.months_filled >= 2 and report.outliers_clipped >= 1
    lima = clean[clean[SERIES_COLUMN] == "LIMA|I"].set_index(PERIOD_COLUMN)["atenciones_mensual"]
    assert lima.loc["2023-06-01"] < 3 * lima.drop(pd.Timestamp("2023-06-01")).max()  # el pico quedó acotado
    counts = clean.groupby(SERIES_COLUMN)[PERIOD_COLUMN].nunique()
    assert counts.nunique() == 1  # todas las series completas y sin huecos


def test_preprocesamiento_descarta_ultimo_mes_incompleto(config, tmp_path):
    generate_source(tmp_path, start_year=2022, end_year=2024, regions=["LIMA", "PIURA"], incomplete_last_month=True)
    frame, _ = _ingest(config, tmp_path)
    clean, report = Preprocessor(config).run(frame)
    assert report.incomplete_last_month == "2024-12"
    assert clean[PERIOD_COLUMN].max() == pd.Timestamp("2024-11-01")


def test_sintetico_es_reproducible(tmp_path):
    generate_source(tmp_path / "a", start_year=2023, end_year=2023, regions=["LIMA"], seed=5)
    generate_source(tmp_path / "b", start_year=2023, end_year=2023, regions=["LIMA"], seed=5)
    a = pd.read_parquet(next((tmp_path / "a").rglob("*.parquet")))
    b = pd.read_parquet(next((tmp_path / "b").rglob("*.parquet")))
    pd.testing.assert_frame_equal(a, b)
    assert np.all(a["atenciones"].astype(int) >= 0) and a.shape[1] == 21
