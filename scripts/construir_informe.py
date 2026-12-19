"""Construye el informe técnico (Word) a partir de ``resultados.json`` y los informes reales de la VPS.

Uso (con ``pip install -r requirements-informe.txt``)::

    python scripts/construir_informe.py --resultados salida_informe --vps carpeta_con_informes_vps \
        --salida docs/INFORME_TECNICO_SIS_MLOPS.docx

Ninguna cifra del análisis se escribe a mano: salen de ``resultados.json``. Las cifras de la corrida de la VPS
(ingesta, preprocesamiento, métricas del champion) están en ``VPS`` y provienen de sus informes JSON.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from docx import Document  # noqa: E402
from docx.enum.section import WD_ORIENT  # noqa: E402,F401
from docx.enum.table import WD_TABLE_ALIGNMENT  # noqa: E402
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK  # noqa: E402
from docx.oxml import OxmlElement  # noqa: E402
from docx.oxml.ns import qn  # noqa: E402
from docx.shared import Cm, Pt, RGBColor  # noqa: E402

TEAL = RGBColor(0x0F, 0x7B, 0x8A)
INK = RGBColor(0x1B, 0x2A, 0x41)
GREY = RGBColor(0x5B, 0x66, 0x78)
AMBER_FILL, GREY_FILL, HEAD_FILL, ZEBRA = "FFF4D6", "F1F3F7", "0F7B8A", "F7F9FB"

# Corrida de la VPS (informes JSON del contenedor de la API, copiados en modo lectura)
VPS = {
    "archivos": 14,
    "filas_leidas": 74_581_049,
    "filas_mensuales": 7_051,
    "segundos_ingesta": 787.16,
    "filas_preproc": 7_437,
    "series": 75,
    "meses_completados": 386,
    "atipicos_recortados": 70,
    "filas_variables": 6_537,
    "train": 5_648,
    "validacion": 441,
    "prueba": 448,
    "mae": 5_589,
    "rmse": 16_109,
    "wape": 0.05258,
    "r2": 0.9903,
    "naive": 0.06443,
    "naive_estacional": 0.07162,
    "mejora": 18.39,
    "arboles": 262,
    "entrenado": "2026-12-12",
    "ci_quality": "2 min 15 s",
    "ci_deploy": "26 min 59 s",
    "ci_total": "29 min 19 s",
}


def n(x: float, d: int = 0) -> str:
    """Número con espacio como separador de miles y coma decimal."""
    s = f"{x:,.{d}f}".replace(",", "\u00a0").replace(".", ",")
    return s.replace("\u00a0", "\u202f") if abs(x) >= 1000 else s


def pc(x: float, d: int = 2) -> str:
    return f"{x * 100:.{d}f}".replace(".", ",") + " %"


def dec(x: float, d: int = 3) -> str:
    return f"{x:.{d}f}".replace(".", ",")


class Informe:
    def __init__(self) -> None:
        self.doc = Document()
        self.tabla_n = 0
        self.figura_n = 0
        self._estilos()

    # ---------------------------------------------------------------- estilos
    def _estilos(self) -> None:
        d = self.doc
        sec = d.sections[0]
        sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
        sec.left_margin = sec.right_margin = Cm(2.4)
        sec.top_margin, sec.bottom_margin = Cm(2.3), Cm(2.2)
        st = d.styles["Normal"]
        st.font.name, st.font.size = "Calibri", Pt(11)
        st.element.rPr.rFonts.set(qn("w:eastAsia"), "Calibri")
        st.paragraph_format.space_after = Pt(6)
        st.paragraph_format.line_spacing = 1.12
        for name, size, color, before, after in (("Heading 1", 17, INK, 18, 8), ("Heading 2", 13.5, TEAL, 12, 5), ("Heading 3", 11.5, INK, 9, 3)):
            h = d.styles[name]
            h.font.name, h.font.size, h.font.bold = "Calibri", Pt(size), True
            h.font.color.rgb = color
            h.element.rPr.rFonts.set(qn("w:ascii"), "Calibri")
            h.element.rPr.rFonts.set(qn("w:hAnsi"), "Calibri")
            h.paragraph_format.space_before, h.paragraph_format.space_after = Pt(before), Pt(after)
            h.paragraph_format.keep_with_next = True
            h.paragraph_format.page_break_before = name == "Heading 1"
        # Pie de página con número
        p = sec.footer.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run("Informe técnico · Proyecto final SIS MLOps · página ")
        r.font.size, r.font.color.rgb = Pt(8.5), GREY
        self._campo(p, "PAGE", 8.5)

    @staticmethod
    def _campo(p: Any, code: str, size: float) -> None:
        r = p.add_run()
        r.font.size, r.font.color.rgb = Pt(size), GREY
        for kind, text in (("begin", None), (None, code), ("end", None)):
            if kind:
                el = OxmlElement("w:fldChar")
                el.set(qn("w:fldCharType"), kind)
            else:
                el = OxmlElement("w:instrText")
                el.set(qn("xml:space"), "preserve")
                el.text = text
            r._r.append(el)

    # ---------------------------------------------------------------- texto
    def _runs(self, p: Any, text: str, size: float | None = None, color: RGBColor | None = None, italic: bool = False) -> None:
        for i, part in enumerate(re.split(r"\*\*", text.replace("`", ""))):
            if not part:
                continue
            r = p.add_run(part)
            r.bold = bool(i % 2)
            r.italic = italic
            if size:
                r.font.size = Pt(size)
            if color is not None:
                r.font.color.rgb = color

    def h1(self, t: str) -> None:
        self.doc.add_heading(t, level=1)

    def h2(self, t: str) -> None:
        self.doc.add_heading(t, level=2)

    def h3(self, t: str) -> None:
        self.doc.add_heading(t, level=3)

    def p(self, t: str, align: int | None = None, after: float | None = None) -> Any:
        para = self.doc.add_paragraph()
        self._runs(para, t)
        if align is not None:
            para.alignment = align
        if after is not None:
            para.paragraph_format.space_after = Pt(after)
        return para

    def bullets(self, items: list[str]) -> None:
        for t in items:
            para = self.doc.add_paragraph(style="List Bullet")
            para.paragraph_format.space_after = Pt(3)
            self._runs(para, t)

    def salto(self) -> None:
        self.doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)

    # ---------------------------------------------------------------- tablas
    @staticmethod
    def _shade(cell: Any, fill: str) -> None:
        tcPr = cell._tc.get_or_add_tcPr()
        shd = OxmlElement("w:shd")
        shd.set(qn("w:val"), "clear")
        shd.set(qn("w:color"), "auto")
        shd.set(qn("w:fill"), fill)
        tcPr.append(shd)

    @staticmethod
    def _borders(table: Any, color: str = "C9D1DC", size: int = 4) -> None:
        tblPr = table._tbl.tblPr
        b = OxmlElement("w:tblBorders")
        for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
            e = OxmlElement(f"w:{edge}")
            e.set(qn("w:val"), "single")
            e.set(qn("w:sz"), str(size))
            e.set(qn("w:space"), "0")
            e.set(qn("w:color"), color)
            b.append(e)
        tblPr.append(b)

    @staticmethod
    def _fixed(table: Any, widths_cm: list[float]) -> None:
        table.autofit = False
        table.alignment = WD_TABLE_ALIGNMENT.CENTER
        lay = OxmlElement("w:tblLayout")
        lay.set(qn("w:type"), "fixed")
        table._tbl.tblPr.append(lay)
        for row in table.rows:
            for cell, w in zip(row.cells, widths_cm, strict=False):
                cell.width = Cm(w)
        for col, w in zip(table.columns, widths_cm, strict=False):
            col.width = Cm(w)

    def caption(self, kind: str, text: str) -> None:
        if kind == "Tabla":
            self.tabla_n += 1
            label = f"Tabla {self.tabla_n}. "
        else:
            self.figura_n += 1
            label = f"Figura {self.figura_n}. "
        para = self.doc.add_paragraph()
        para.paragraph_format.space_after = Pt(4 if kind == "Tabla" else 10)
        para.paragraph_format.keep_with_next = kind == "Tabla"
        r = para.add_run(label)
        r.bold, r.font.size, r.font.color.rgb = True, Pt(9.5), INK
        r2 = para.add_run(text)
        r2.italic, r2.font.size, r2.font.color.rgb = True, Pt(9.5), GREY

    def tabla(self, caption: str, header: list[str], rows: list[list[str]], widths: list[float], size: float = 9.5, align_right_from: int | None = None, bold_rows: set[int] | None = None) -> None:
        self.caption("Tabla", caption)
        t = self.doc.add_table(rows=1, cols=len(header))
        self._borders(t)
        for i, h in enumerate(header):
            c = t.rows[0].cells[i]
            self._shade(c, HEAD_FILL)
            c.paragraphs[0].paragraph_format.space_after = Pt(2)
            r = c.paragraphs[0].add_run(h)
            r.bold, r.font.size, r.font.color.rgb = True, Pt(size), RGBColor(0xFF, 0xFF, 0xFF)
            if align_right_from is not None and i >= align_right_from:
                c.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.RIGHT
        trPr = t.rows[0]._tr.get_or_add_trPr()
        th = OxmlElement("w:tblHeader")
        th.set(qn("w:val"), "true")
        trPr.append(th)
        for ri, row in enumerate(rows):
            cells = t.add_row().cells
            cant = OxmlElement("w:cantSplit")
            t.rows[-1]._tr.get_or_add_trPr().append(cant)
            for i, val in enumerate(row):
                c = cells[i]
                if ri % 2:
                    self._shade(c, ZEBRA)
                para = c.paragraphs[0]
                para.paragraph_format.space_after = Pt(2)
                self._runs(para, val, size=size)
                if bold_rows and ri in bold_rows:
                    for run in para.runs:
                        run.bold = True
                if align_right_from is not None and i >= align_right_from:
                    para.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        self._fixed(t, widths)
        self.doc.add_paragraph().paragraph_format.space_after = Pt(4)

    def evidencia(self, titulo: str, lineas: list[str]) -> None:
        para = self.doc.add_paragraph()
        para.paragraph_format.space_after = Pt(2)
        para.paragraph_format.keep_with_next = True
        r = para.add_run(titulo)
        r.bold, r.font.size, r.font.color.rgb = True, Pt(9.5), TEAL
        t = self.doc.add_table(rows=1, cols=1)
        self._borders(t, "D5DAE3")
        c = t.rows[0].cells[0]
        self._shade(c, GREY_FILL)
        first = True
        for line in lineas:
            q = c.paragraphs[0] if first else c.add_paragraph()
            first = False
            q.paragraph_format.space_after = Pt(0)
            q.paragraph_format.line_spacing = 1.0
            rr = q.add_run(line)
            rr.font.name, rr.font.size = "Consolas", Pt(8.3)
            rr._element.rPr.rFonts.set(qn("w:eastAsia"), "Consolas")
        self._fixed(t, [16.2])
        self.doc.add_paragraph().paragraph_format.space_after = Pt(4)

    def captura_pendiente(self, titulo: str, detalle: str) -> None:
        """Recuadro ámbar: lugar donde el equipo debe pegar una captura que solo ellos pueden tomar."""
        t = self.doc.add_table(rows=1, cols=1)
        self._borders(t, "D98E04", 8)
        c = t.rows[0].cells[0]
        self._shade(c, AMBER_FILL)
        q = c.paragraphs[0]
        q.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = q.add_run(f"[PEGAR CAPTURA] {titulo}")
        r.bold, r.font.size = True, Pt(10)
        q2 = c.add_paragraph()
        q2.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r2 = q2.add_run(detalle)
        r2.font.size, r2.italic = Pt(9), True
        self._fixed(t, [16.2])
        self.doc.add_paragraph().paragraph_format.space_after = Pt(2)

    def figura(self, path: Path, caption: str, width_cm: float = 15.6) -> None:
        para = self.doc.add_paragraph()
        para.alignment = WD_ALIGN_PARAGRAPH.CENTER
        para.paragraph_format.keep_with_next = True
        para.paragraph_format.space_after = Pt(2)
        para.add_run().add_picture(str(path), width=Cm(width_cm))
        self.caption("Figura", caption)

    def toc(self) -> None:
        para = self.doc.add_paragraph()
        r = para.add_run()
        for kind, text in (("begin", None), (None, 'TOC \\o "1-2" \\h \\z \\u'), ("separate", None), ("end", None)):
            if kind:
                el = OxmlElement("w:fldChar")
                el.set(qn("w:fldCharType"), kind)
            else:
                el = OxmlElement("w:instrText")
                el.set(qn("xml:space"), "preserve")
                el.text = text
            r._r.append(el)
            if kind == "separate":
                t = OxmlElement("w:t")
                t.text = "Haga clic derecho y elija «Actualizar campo» para generar el índice."
                r._r.append(t)


def diagrama_medallon(out: Path, v: dict[str, Any]) -> Path:
    fig, ax = plt.subplots(figsize=(10.4, 3.9))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 36)
    ax.axis("off")
    boxes = [
        (1, "BRONCE", "#9a6b3f", ["14 zips de datos abiertos del SIS", "MinIO · bucket brayan · Clase_28_11/", f"{n(v['filas_leidas'])} filas · 2017-2025", "Solo lectura: nunca se modifica"]),
        (35, "PLATA", "#6b7a8f", ["Serie mensual por región y nivel", f"{n(v['filas_mensuales'])} filas → {n(v['filas_preproc'])} tras limpiar", "11 reglas de calidad (bloquean)", "Atípicos recortados, meses vacíos = 0"]),
        (69, "ORO", "#c79a1b", [f"Variables: {n(v['filas_variables'])} × 20", "Champion v4 + registro de versiones", "Informes por etapa y cubo de análisis", "Pronósticos, API y agente"]),
    ]
    for x, title, color, lines in boxes:
        ax.add_patch(plt.Rectangle((x, 4), 30, 28, fc=color, ec="none", alpha=0.14))
        ax.add_patch(plt.Rectangle((x, 28), 30, 4, fc=color, ec="none"))
        ax.text(x + 15, 30, title, ha="center", va="center", color="white", fontsize=12, fontweight="bold")
        for i, line in enumerate(lines):
            ax.text(x + 1.5, 24.5 - i * 5.2, line, fontsize=9.4, color="#1b2a41", va="center")
    for x0, label in ((31.3, "ingesta"), (65.3, "variables")):
        ax.annotate("", xy=(x0 + 3, 18), xytext=(x0 - 0.2, 18), arrowprops={"arrowstyle": "-|>", "color": "#1b2a41", "lw": 1.6})
        ax.text(x0 + 1.4, 22, label, ha="center", fontsize=7.6, color="#5b6678")
    ax.text(50, 1.6, "Cada capa escribe un informe JSON (reports/) con filas de entrada y salida: así se traza el dato de punta a punta.", ha="center", fontsize=8.2, color="#5b6678", style="italic")
    path = out / "fig_medallon.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def extracto(path: Path, inicio: str, fin: str | None = None, max_lineas: int = 40) -> list[str]:
    lineas = path.read_text(encoding="utf-8").splitlines()
    i = next(k for k, line in enumerate(lineas) if inicio in line)
    j = len(lineas)
    if fin:
        j = next((k for k in range(i + 1, len(lineas)) if fin in lineas[k]), len(lineas))
    return [line.rstrip() for line in lineas[i : min(j, i + max_lineas)]]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--resultados", required=True, help="Carpeta con resultados.json y las figuras")
    ap.add_argument("--vps", required=True, help="Carpeta con validation_report.json y features.parquet de la VPS")
    ap.add_argument("--salida", required=True)
    ap.add_argument("--repo", default=".", help="Raíz del repositorio (para los extractos de código)")
    a = ap.parse_args()
    res, vps_dir, repo = Path(a.resultados), Path(a.vps), Path(a.repo)
    R = json.loads((res / "resultados.json").read_text(encoding="utf-8"))
    val = json.loads((vps_dir / "validation_report.json").read_text(encoding="utf-8"))
    feats = pd.read_parquet(vps_dir / "features.parquet")
    E, LIN, ARB, EX, TS, BL = R["eda"], R["lineales"], R["arboles"], R["explicabilidad"], R["serie_temporal"], R["baselines"]
    GR = R["error_por_grupo"]
    figs = {p.stem: p for p in res.glob("fig_*.png")}
    figs["fig_medallon"] = diagrama_medallon(res, VPS)

    D = Informe()
    d = D.doc

    # ============================================================ PORTADA
    def centro(texto: str, size: float, bold: bool = False, color: RGBColor = INK, after: float = 4, caps: bool = False) -> None:
        para = d.add_paragraph()
        para.alignment = WD_ALIGN_PARAGRAPH.CENTER
        para.paragraph_format.space_after = Pt(after)
        r = para.add_run(texto.upper() if caps else texto)
        r.bold, r.font.size, r.font.color.rgb = bold, Pt(size), color

    centro("Universidad Nacional Mayor de San Marcos", 15, True, after=0)
    centro("Universidad del Perú. Decana de América", 10, color=GREY, after=0)
    centro("Dirección General de Estudios de Posgrado", 10.5, after=0)
    centro("Facultad de Ingeniería de Sistemas e Informática", 10.5, after=0)
    centro("Unidad de Posgrado", 10.5, after=60)
    centro("INFORME TÉCNICO DEL PROYECTO FINAL", 13, True, TEAL, after=10)
    centro("Pronóstico de atenciones del SIS con MLOps, RAG y agente", 21, True, INK, after=6)
    centro("Arquitectura medallón, modelos supervisados, explicabilidad y series de tiempo, con gobierno de datos y pruebas integrales", 12, False, GREY, after=48)
    centro("Maestría en Analítica de Datos e Inteligencia Artificial", 11.5, True, after=2)
    centro("Analítica Predictiva, Prescriptiva y de Optimización", 11.5, after=2)
    centro("Docente: Mg. Claudio Arango Palomino", 11, after=2)
    centro("Entorno: VPS, MinIO, Docker, GitHub Actions, Python", 10.5, color=GREY, after=26)
    centro("Integrantes", 11, True, after=2)
    for nombre in ("Randy Rodriguez Flores", "[Completar con el resto de integrantes del grupo]"):
        centro(nombre, 11, after=1)
    centro("Lima, diciembre de 2026", 11, color=GREY, after=0)

    t = d.add_paragraph()
    t.paragraph_format.page_break_before = True
    rt = t.add_run("Tabla de contenido")
    rt.bold, rt.font.size, rt.font.color.rgb = True, Pt(17), INK
    D.toc()

    # ============================================================ RESUMEN
    xg, rf, lasso, enet = ARB["XGBoost"], ARB["Random Forest"], LIN["Lasso (L1)"], LIN["ElasticNet (L1+L2)"]
    d.add_heading("Resumen ejecutivo", level=1)
    D.p(
        f"Se construyó un flujo MLOps reproducible que pronostica las atenciones mensuales del Seguro Integral de Salud (SIS) por región y nivel de "
        f"establecimiento ({VPS['series']} series). Los {VPS['archivos']} archivos de origen ({n(VPS['filas_leidas'])} filas, 2017-2025) se conservan intactos en "
        f"**Bronce** (MinIO), se limpian y validan con 11 reglas en **Plata** ({n(VPS['filas_mensuales'])} filas mensuales) y se publican en **Oro** "
        f"({n(VPS['filas_variables'])} filas con 20 variables, modelo champion, informes y cubo de análisis). Cada push a GitHub ejecuta calidad de código y pruebas "
        f"y, si pasan, entrena en la VPS, registra el modelo y reinicia la API; sobre ella funciona un agente con RAG y herramientas."
    )
    D.p(
        f"**Resultado central.** XGBoost, champion v4, obtuvo un WAPE de {pc(VPS['wape'])} en los seis meses reservados (2025-07 a 2025-12), frente a "
        f"{pc(VPS['naive'])} del baseline naive ({dec(VPS['mejora'], 1)} % de mejora) y R² de {dec(VPS['r2'])}. En una reproducción local con la misma partición, "
        f"XGBoost ({pc(xg['test']['wape'])}) superó a Lasso ({pc(lasso['test']['wape'])}), ElasticNet ({pc(enet['test']['wape'])}) y Random Forest "
        f"({pc(rf['test']['wape'])}); la optimización con Optuna mejoró la validación pero no la prueba."
    )
    D.p(
        f"**Explicabilidad.** Tres variables del pasado reciente (lag_1, roll_mean_3 y ewm_mean) concentran el {dec(EX['shap_top3_pct'], 1)} % de la contribución SHAP: "
        f"el modelo predice sobre todo a partir del mes anterior. **Serie temporal.** A 6 meses, el naive estacional ({pc(TS['metricas_test']['Naive estacional (12 meses atrás)']['wape'])}) "
        f"superó a ARIMA y SARIMA; a 1 mes, la suma de las predicciones de XGBoost ({pc(TS['metricas_test_1_mes']['XGBoost (suma de las series)']['wape'])}) fue la mejor."
    )
    D.p(
        "**Límites que conviene conocer:** en Lima Metropolitana nivel I (la serie más grande) el método naive supera al modelo, las series de nivel 0 son intermitentes y "
        "el modelo las pronostica mal, y el monitoreo de deriva existe pero no se ejecuta en el despliegue."
    )

    d.add_heading("Respuesta a la pregunta central", level=2)
    D.p(f"**¿Qué variables explican y permiten predecir las atenciones?** El nivel reciente de la propia serie: lag_1, roll_mean_3 y ewm_mean suman {dec(EX['shap_top3_pct'], 1)} % de la contribución SHAP; la estacionalidad (month) aporta cerca de {dec(EX['shap_share_top']['month'] * 100, 1)} %. Es capacidad predictiva, no causalidad.")
    D.p(f"**¿Qué modelo ofrece el mejor equilibrio?** XGBoost con parámetros por defecto: menor WAPE en prueba ({pc(xg['test']['wape'])}), entrena en {dec(xg['segundos'], 1)} s y es interpretable con SHAP. Los modelos lineales regularizados quedan cerca ({pc(lasso['test']['wape'])}), con la ventaja de ser simples y de tener el menor RMSE y el mayor R².")

    # ============================================================ 1
    D.h1("1. Planteamiento y alcance")
    D.p(
        "**Pregunta analítica.** ¿Cuántas atenciones tendrá cada región y nivel de establecimiento el próximo mes, qué variables lo explican y qué modelo ofrece el mejor equilibrio "
        "entre precisión, generalización, costo de cómputo e interpretabilidad? La variable objetivo es el número de atenciones mensuales (atenciones_mensual) y el pronóstico "
        "es a un mes (horizonte 1), con la historia hasta el mes anterior."
    )
    D.p("**Alcance.** Datos abiertos del SIS (Perú), 2017-2025. Además del modelo, el proyecto incluye la capa de servicio (API), un agente con RAG, gobierno de datos, pruebas integrales y despliegue continuo, porque el docente pidió presentarlo como una propuesta real de producción.")
    D.h2("1.1. CRISP-DM aplicado")
    D.tabla(
        "Correspondencia entre CRISP-DM y el trabajo realizado.",
        ["Etapa", "Aplicación en el proyecto"],
        [
            ["Comprensión del negocio", "Anticipar las atenciones mensuales por región y nivel para planificar personal y recursos."],
            ["Comprensión de datos", "Esquema de 17 columnas, nulos, duplicados, distribuciones, cobertura temporal y composición por nivel (sección 3)."],
            ["Preparación", f"Agregación mensual, normalización de nombres, meses vacíos = 0, recorte de {VPS['atipicos_recortados']} atípicos y 11 reglas de calidad en Plata."],
            ["Modelado", "Regresión lineal y regularizada (OLS, Ridge, Lasso, ElasticNet); Random Forest y XGBoost; optimización con Optuna; baselines naive; ARIMA y SARIMA."],
            ["Evaluación", "MAE, RMSE, R², sMAPE y WAPE (principal) en el tramo de prueba no visto; partición cronológica; validación cruzada temporal."],
            ["Despliegue", "Integración y despliegue continuos en la VPS, API, agente con RAG, registro champion/challenger, auditoría y pruebas integrales."],
        ],
        [4.2, 12.0],
    )
    D.h2("1.2. Variables candidatas, riesgos y decisión")
    D.p("Cada variable se evaluó por riesgo de fuga de información, cardinalidad y utilidad. Las variables derivadas del pasado usan solo datos hasta el mes anterior (horizonte 1), de modo que ninguna fila ve su propio resultado.")
    D.tabla(
        "Variables candidatas, riesgos y decisión de uso.",
        ["Variable", "Rol", "Riesgo / observación", "Decisión"],
        [
            ["atenciones_mensual", "Objetivo", f"Asimétrica (asimetría {dec(E['descripcion']['asimetria'], 2)}); {n(E['descripcion']['ceros'])} meses con cero.", "Variable objetivo"],
            ["lag_1, lag_2, lag_3, lag_6, lag_12", "Predictoras", "Rezagos del propio objetivo; correlación muy alta entre sí.", "Usar (solo pasado)"],
            ["roll_mean/std (3, 6, 12), ewm_mean, expanding_mean, momentum", "Predictoras", "Resúmenes móviles del pasado; ventana cerrada en t−1.", "Usar"],
            ["month, quarter, month_sin, month_cos", "Calendario", "Capturan estacionalidad; aportan poco (sección 5.5).", "Usar"],
            ["region, nivel_eess", "Categóricas", "Baja cardinalidad (regiones y 4 niveles).", "Usar (categoría)"],
            ["provincia, sexo, grupo_edad, servicio, plan_seguro", "Dimensión", "Alta cardinalidad; no existen como serie completa para el pronóstico.", "Solo cubo descriptivo"],
            ["UBIGEO, distrito, IPRESS, unidad ejecutora", "Identificador", "Granularidad de establecimiento; riesgo de sobreajuste y sin uso para el pronóstico regional.", "Excluir"],
        ],
        [4.0, 2.7, 6.7, 2.8],
        size=9,
    )

    # ============================================================ 2
    D.h1("2. Arquitectura Medallion y trazabilidad (punto 4)")
    D.p("Los datos se organizan en tres capas con una sola regla: el dato de origen nunca se toca. Bronce se lee, Plata se calcula y se valida, y Oro contiene lo que consumen el modelo, la API y el agente.")
    D.figura(figs["fig_medallon"], "Capas medallón del proyecto y su contenido en la última corrida de la VPS.", 16.0)
    D.tabla(
        "Capas, evidencia y finalidad.",
        ["Capa", "Dónde y qué contiene", "Finalidad"],
        [
            ["Bronce", f"MinIO, bucket brayan, prefijo Clase_28_11/: {VPS['archivos']} archivos zip OPENDATA_DS_01_*_ATENCIONES_0.zip (33 a 130 MiB cada uno, 2017-2025).", "Fuente original; solo lectura."],
            ["Plata", f"datasets/interim y reports/: serie mensual por región y nivel ({n(VPS['filas_mensuales'])} → {n(VPS['filas_preproc'])} filas tras limpiar), informe de validación con 11 reglas.", "Dato preparado y controlado."],
            ["Oro", f"datasets/processed/features.parquet ({n(VPS['filas_variables'])} × 20), models/ (champion y registro de versiones), reports/ (evaluación, pronóstico, auditoría) y cubo de análisis.", "Resultados finales para el modelo, la API y el agente."],
        ],
        [2.0, 10.6, 3.6],
    )
    D.p("**Inmutabilidad de Bronce.** El pipeline solo descarga los zips (y reutiliza la descarga si ya existe); no hay ninguna escritura al bucket de origen. La única función de subida a MinIO del código copia artefactos del modelo, está desactivada (artifacts.upload_to_minio: false) y apuntaría a otro bucket.")
    D.p("**Nota sobre nombres.** Las carpetas del repositorio se llaman raw, interim y processed por herencia del plan inicial; datasets/raw ya contiene datos agregados, así que no equivale a Bronce. La correspondencia de esta sección es la que rige.")
    D.evidencia(
        "Evidencia de ejecución: ingesta de Bronce (informe de ingesta, corrida de la VPS)",
        [
            f"archivos leídos      : {VPS['archivos']}",
            f"filas leídas         : {VPS['filas_leidas']:,}".replace(",", ","),
            f"filas mensuales      : {VPS['filas_mensuales']:,}",
            f"tiempo de ingesta    : {VPS['segundos_ingesta']} s",
        ],
    )
    D.captura_pendiente("Listado de MinIO: bucket brayan / Clase_28_11 con los 14 zips", "Tomar desde la consola de MinIO (puerto 9001 de la VPS) o con mc ls. Debe verse el nombre y tamaño de cada archivo.")

    # ============================================================ 3
    D.h1("3. Exploración y calidad de datos (punto 5)")
    D.h2("3.1. Registros, esquema y lectura correcta del CSV")
    D.p(
        "Cada zip contiene un CSV con 17 columnas: AÑO, MES, REGION, PROVINCIA, UBIGEO_DISTRITO, DISTRITO, COD_UNIDAD_EJECUTORA, DESC_UNIDAD_EJECUTORA, COD_IPRESS, IPRESS, NIVEL_EESS, PLAN_SEGURO, "
        f"COD_SERVICIO, DESC_SERVICIO, SEXO, GRUPO_EDAD y ATENCIONES. La ingesta lee los archivos por bloques, normaliza los nombres de columna y de región (mayúsculas, sin tildes) y agrega por mes, región y nivel. "
        f"Entre los {VPS['archivos']} archivos se leyeron {n(VPS['filas_leidas'])} filas en {n(VPS['segundos_ingesta'])} s, y se obtuvieron {n(VPS['filas_mensuales'])} filas mensuales."
    )
    D.h2("3.2. Clasificación de variables")
    D.tabla(
        "Clasificación de las columnas según su uso.",
        ["Tipo", "Columnas", "Uso"],
        [
            ["Tiempo", "AÑO, MES", "Define el periodo (primer día del mes)."],
            ["Medida", "ATENCIONES", "Se suma por mes; es el objetivo."],
            ["Dimensiones del pronóstico", "REGION, NIVEL_EESS", "Forman las series (región | nivel)."],
            ["Dimensiones descriptivas", "SEXO, GRUPO_EDAD, DESC_SERVICIO, PLAN_SEGURO, PROVINCIA", "Cubo de análisis del agente; no entran al modelo."],
            ["Identificadores", "UBIGEO_DISTRITO, DISTRITO, COD_UNIDAD_EJECUTORA, DESC_UNIDAD_EJECUTORA, COD_IPRESS, IPRESS, COD_SERVICIO", "No se usan."],
        ],
        [3.6, 8.2, 4.4],
    )
    D.h2("3.3. Valores faltantes")
    zeros = feats.assign(cero=feats["atenciones_mensual"] == 0).groupby("nivel_eess", observed=True)["cero"].agg(["sum", "size"])
    D.p(
        f"La tabla de variables ({n(E['filas'])} filas × {E['variables']} variables) no tiene valores nulos ({E['nulos_totales']}); las reglas de calidad de Plata exigen menos de 5 % de nulos en periodo, región, nivel y objetivo y la corrida dio 0 % en las cuatro. "
        f"Lo que sí existe son **meses con cero atenciones**: {n(E['descripcion']['ceros'])} ({dec(E['descripcion']['ceros'] / E['filas'] * 100, 1)} % de las filas). En esta fuente un mes sin atenciones es un cero real, no un dato faltante, por lo que el preprocesamiento completó los meses vacíos con 0 ({VPS['meses_completados']} meses completados)."
    )
    D.tabla(
        "Meses con cero atenciones por nivel de establecimiento.",
        ["Nivel", "Filas", "Meses con cero", "% de las filas del nivel"],
        [[str(k), n(int(v["size"])), n(int(v["sum"])), dec(v["sum"] / v["size"] * 100, 1) + " %"] for k, v in zeros.iterrows()],
        [3.0, 3.6, 4.2, 5.4],
        align_right_from=1,
    )
    D.h2("3.4. Duplicados y regla de tratamiento")
    D.p("Al agregar por mes, región y nivel, cada combinación aparece una sola vez. La regla duplicados de Plata lo verifica sobre la serie resultante y dio 0 % en la corrida. Los zips no se deduplican fila a fila porque cada fila ya es un conteo agregado.")
    D.h2("3.5. Estadística descriptiva y valores atípicos")
    ds = E["descripcion"]
    D.tabla(
        "Estadística descriptiva de las atenciones mensuales por serie (tabla de variables).",
        ["Estadístico", "Valor", "Estadístico", "Valor"],
        [
            ["Media", n(ds["media"]), "Percentil 95", n(ds["p95"])],
            ["Desviación estándar", n(ds["desv"]), "Máximo", n(ds["max"])],
            ["Mínimo", n(ds["min"]), "Asimetría", dec(ds["asimetria"], 2)],
            ["Percentil 25", n(ds["p25"]), "Curtosis", dec(ds["curtosis"], 2)],
            ["Mediana", n(ds["mediana"]), "Coeficiente de variación", dec(ds["cv"], 2)],
            ["Percentil 75", n(ds["p75"]), "Meses con cero", n(ds["ceros"])],
        ],
        [4.2, 3.6, 4.6, 3.8],
        align_right_from=1,
    )
    D.p(
        f"La distribución es muy asimétrica y de cola larga (la media supera casi tres veces a la mediana): conviven series de decenas y de millones de atenciones. Por eso la métrica principal es el WAPE, que no se distorsiona por la escala. "
        f"Con la regla del rango intercuartílico sobre log(1 + atenciones) se marcan {n(E['atipicos_iqr_log'])} filas ({dec(E['atipicos_pct'], 1)} %), casi todas valores muy bajos de series pequeñas. "
        f"El preprocesamiento recortó {VPS['atipicos_recortados']} picos con una regla más laxa (factor 3,0 del rango intercuartílico) porque los picos estacionales legítimos no deben eliminarse."
    )
    D.h2("3.6. Distribuciones")
    D.figura(figs["fig_eda_distribucion"], "Distribución de las atenciones (escala logarítmica) y su dispersión por nivel de establecimiento.", 15.4)
    D.h2("3.7. Composición por nivel de establecimiento")
    D.tabla(
        "Series, volumen y participación por nivel.",
        ["Nivel", "Series", "Filas", "Media mensual", "Participación del total"],
        [[x["nivel_eess"], n(x["series"]), n(x["filas"]), n(x["media"]), dec(x["participacion_pct"], 1) + " %"] for x in E["por_nivel"]],
        [2.4, 2.6, 3.0, 4.0, 4.2],
        align_right_from=1,
    )
    D.p("El nivel I (atención primaria) concentra más de ocho de cada diez atenciones; el nivel 0 es marginal y muy intermitente. Esto condiciona la lectura de los errores por nivel (sección 5.6).")
    D.h2("3.8. Correlaciones")
    D.figura(figs["fig_eda_correlacion"], "Correlación de Pearson de las variables con las atenciones del mes.", 12.4)
    top = list(E["correlacion_objetivo"].items())
    D.p(f"Las variables del pasado reciente tienen correlaciones de {dec(top[0][1], 3)} (lag_1) a {dec(top[9][1], 3)} con el objetivo, y están muy correlacionadas entre sí. Esa multicolinealidad es la razón por la que la regularización (sección 4) y las importancias por ganancia y SHAP (sección 5.5) reparten el crédito de forma distinta.")
    D.h2("3.9. Reglas de calidad y generación de Plata")
    D.p(f"La capa Plata se genera con el preprocesamiento (normalización de nombres, completar meses vacíos, recorte de atípicos, descarte del último mes si está incompleto) y se valida con 11 reglas. Diez bloquean el pipeline y una solo avisa. En la corrida de la VPS todas pasaron: {n(VPS['filas_mensuales'])} filas → {n(VPS['filas_preproc'])} tras el preprocesamiento, {VPS['series']} series.")
    rows = [[c["check"], "bloquea" if c["severity"] == "error" else "avisa", str(c["detail"]).replace("%", " %").replace("  ", " "), "OK" if c["ok"] else "FALLA"] for c in val["checks"]]
    D.tabla("Reglas de validación de Plata y resultado de la corrida de la VPS.", ["Regla", "Si falla", "Resultado", "Estado"], rows, [5.0, 2.2, 7.4, 1.6], size=9)
    D.p("**Un caso real.** Con un solo archivo (12 meses) la regla cobertura_temporal dio «12 meses (mínimo 24)», detuvo el despliegue y evitó entrenar con datos insuficientes; al leer los 14 archivos la cobertura pasó a 108 meses.")

    # ============================================================ 4
    D.h1("4. Regresión, regularización y evaluación (punto 6)")
    D.h2("4.1. Muestra y partición")
    D.p("La evaluación respeta el orden del tiempo: se entrena con el pasado y se prueba con el futuro. No se usa partición aleatoria porque filtraría información del futuro a las filas de entrenamiento.")
    pt = E["particion"]
    fp = E["filas_particion"]
    D.tabla(
        "Partición cronológica.",
        ["Tramo", "Periodo", "Filas", "Uso"],
        [
            ["Entrenamiento", pt["train"], n(fp["train"]), "Ajuste de parámetros; la validación cruzada temporal se hace aquí."],
            ["Validación", pt["validation"], n(fp["validation"]), "Parada temprana y selección entre candidatos."],
            ["Prueba", pt["test"], n(fp["test"]), "Evaluación final; nunca se usa para ajustar."],
        ],
        [2.8, 3.6, 1.8, 8.0],
    )
    D.h2("4.2. Variables predictoras y preprocesamiento sin fuga")
    D.p(
        "Para los modelos lineales las variables numéricas se estandarizan y las categóricas (región y nivel) se codifican en columnas binarias; ambos pasos se ajustan **solo con el tramo de entrenamiento** dentro de un Pipeline, "
        "de modo que la validación y la prueba no influyen en las medias ni en las categorías. El objetivo también se estandariza para que la penalización alfa sea comparable. "
        "La penalización se elige con validación cruzada temporal (TimeSeriesSplit de 4 pliegues sobre el entrenamiento ordenado por periodo) y el error MAE."
    )
    D.h2("4.3. Modelos lineales y resultados")
    ordl = ["Regresión lineal (OLS)", "Ridge (L2)", "Lasso (L1)", "ElasticNet (L1+L2)"]
    D.tabla(
        "Modelos lineales: parámetros elegidos y métricas (validación y prueba).",
        ["Modelo", "Parámetros", "Coef. en cero", "WAPE val.", "WAPE prueba", "MAE prueba", "RMSE prueba", "R² prueba"],
        [
            [
                k,
                (", ".join(f"{a}={dec(b, 3)}" for a, b in LIN[k]["params"].items()) or "—"),
                f"{LIN[k]['coef_cero']} de {LIN[k]['coef_total']}",
                pc(LIN[k]["val"]["wape"]),
                pc(LIN[k]["test"]["wape"]),
                n(LIN[k]["test"]["mae"]),
                n(LIN[k]["test"]["rmse"]),
                dec(LIN[k]["test"]["r2"], 4),
            ]
            for k in ordl
        ],
        [3.5, 2.8, 1.7, 1.6, 1.7, 1.6, 1.8, 1.5],
        size=8.3,
        align_right_from=3,
    )
    D.figura(figs["fig_regresion_alpha"], "Error de validación cruzada temporal según la penalización alfa (Ridge y Lasso).", 11.8)
    D.h2("4.4. Interpretación")
    D.bullets(
        [
            f"**La regularización ayuda en WAPE:** OLS y Ridge quedan en {pc(LIN['Regresión lineal (OLS)']['test']['wape'])} y {pc(LIN['Ridge (L2)']['test']['wape'])}, mientras Lasso y ElasticNet bajan a {pc(lasso['test']['wape'])} y {pc(enet['test']['wape'])}. Con variables tan correlacionadas, la penalización L1 selecciona: Lasso conserva {lasso['coef_total'] - lasso['coef_cero']} de {lasso['coef_total']} coeficientes.",
            f"**Pero el RMSE cuenta otra historia:** OLS ({n(LIN['Regresión lineal (OLS)']['test']['rmse'])}) y Ridge tienen el menor RMSE y el mayor R². El RMSE lo dominan las series enormes (Lima), donde un modelo lineal extrapola bien porque la serie sigue su nivel reciente; el WAPE pesa también las series chicas.",
            f"**Solo Lasso y ElasticNet superan al baseline naive** ({pc(BL['naive']['wape'])}); OLS y Ridge quedan ligeramente peor que repetir el último mes. Ninguno alcanza al XGBoost de la sección 5. Ridge no ayuda porque encoge los coeficientes pero no elimina variables; Lasso y ElasticNet sí.",
            "**Sobre la figura 4:** con alfa mayor o igual a 1 Lasso anula todos los coeficientes y el modelo solo predice la media, de ahí el salto del error; la penalización útil está entre 0,001 y 0,03.",
            f"**Coeficientes dominantes de Lasso:** {', '.join(f'{k.split(chr(95) * 2)[-1]} ({dec(v, 2)})' for k, v in list(lasso['coef_top'].items())[:4])} (en unidades de desviaciones estándar).",
        ]
    )

    # ============================================================ 5
    D.h1("5. Ensembles, optimización y explicabilidad (punto 7)")
    D.h2("5.1. Configuración de los modelos")
    D.p(
        "Random Forest: 300 árboles, profundidad máxima 16, mínimo 2 observaciones por hoja y 70 % de las variables por división. XGBoost: tasa de aprendizaje 0,05, profundidad 6, submuestreo 0,8, muestreo de columnas 0,8, regularización L2 de 1,0 "
        f"y hasta 1 000 árboles con parada temprana de 50 rondas sobre la validación (se detuvo en {xg['arboles']} árboles en esta reproducción y en {VPS['arboles']} en la VPS)."
    )
    D.figura(figs["fig_curva_aprendizaje"], "Curva de aprendizaje de XGBoost: el error de validación deja de mejorar y el entrenamiento se detiene.", 12.2)
    D.h2("5.2. Optimización de hiperparámetros")
    D.p(
        "Se usó Optuna (muestreo TPE con poda por mediana). La función objetivo es el WAPE medio de una validación cruzada de ventana expansiva (3 pliegues) sobre entrenamiento y validación; **el tramo de prueba no participa**. "
        f"Se corrieron {ARB['XGBoost + Optuna']['optuna_pruebas']} pruebas para XGBoost ({n(ARB['XGBoost + Optuna']['optuna_segundos'])} s) y {ARB['Random Forest + Optuna']['optuna_pruebas']} para Random Forest ({n(ARB['Random Forest + Optuna']['optuna_segundos'])} s). "
        "Esta optimización se ejecutó localmente para este informe; el despliegue entrena con los parámetros por defecto (la búsqueda existe en el código con la opción --optimize pero no se usa en el despliegue)."
    )
    D.figura(figs["fig_optuna_historial"], "Historial de Optuna: cada punto es una prueba y la línea oscura el mejor valor hasta el momento.", 15.6)
    xo, ro = ARB["XGBoost + Optuna"], ARB["Random Forest + Optuna"]
    D.tabla(
        "Efecto de la optimización: parámetros por defecto frente a optimizados.",
        ["Modelo", "WAPE validación", "WAPE prueba", "Mejor valor de la validación cruzada"],
        [
            ["XGBoost (por defecto)", pc(xg["val"]["wape"]), pc(xg["test"]["wape"]), "—"],
            ["XGBoost + Optuna", pc(xo["val"]["wape"]), pc(xo["test"]["wape"]), pc(xo["optuna_mejor_cv_wape"])],
            ["Random Forest (por defecto)", pc(rf["val"]["wape"]), pc(rf["test"]["wape"]), "—"],
            ["Random Forest + Optuna", pc(ro["val"]["wape"]), pc(ro["test"]["wape"]), pc(ro["optuna_mejor_cv_wape"])],
        ],
        [5.0, 3.4, 3.2, 4.6],
        align_right_from=1,
    )
    D.p(
        f"Parámetros hallados para XGBoost: " + ", ".join(f"{k}={dec(v, 3) if isinstance(v, float) else v}" for k, v in xo["params"].items()) + ". "
        f"Para Random Forest: " + ", ".join(f"{k}={dec(v, 3) if isinstance(v, float) else v}" for k, v in ro["params"].items()) + "."
    )
    D.p(
        f"**Hallazgo.** Optuna mejoró la validación (XGBoost de {pc(xg['val']['wape'])} a {pc(xo['val']['wape'])}) pero **empeoró la prueba** ({pc(xg['test']['wape'])} a {pc(xo['test']['wape'])}). "
        "Con 441 filas de validación y diferencias de décimas de punto, la búsqueda se ajustó al ruido de ese tramo. Es un resultado habitual cuando el espacio de búsqueda es amplio y los datos de validación son pocos."
    )
    D.h2("5.3. Comparación final de modelos")
    cand = [("Naive (lag 1)", BL["naive"]), ("Naive estacional (lag 12)", BL["seasonal_naive"])]
    filas = []
    for k, v in cand:
        filas.append([k, pc(v["val"]["wape"]), pc(v["test"]["wape"]), n(v["test"]["mae"]), n(v["test"]["rmse"]), dec(v["test"]["r2"], 4), "—"])
    for k in [*ordl, "Random Forest", "Random Forest + Optuna", "XGBoost", "XGBoost + Optuna"]:
        v = LIN.get(k) or ARB[k]
        filas.append([k, pc(v["val"]["wape"]), pc(v["test"]["wape"]), n(v["test"]["mae"]), n(v["test"]["rmse"]), dec(v["test"]["r2"], 4), dec(v["segundos"], 1) + " s"])
    D.tabla(
        "Comparación de todos los candidatos sobre la misma partición.",
        ["Modelo", "WAPE val.", "WAPE prueba", "MAE prueba", "RMSE prueba", "R² prueba", "Ajuste"],
        filas,
        [4.5, 1.9, 2.1, 2.0, 2.1, 1.9, 1.7],
        size=8.6,
        align_right_from=1,
    )
    D.figura(figs["fig_comparacion_modelos"], "Error en el tramo de prueba (WAPE) de todos los modelos y de los baselines.", 14.2)
    D.p(f"**Nota sobre la cifra de XGBoost.** La corrida oficial de la VPS dio un WAPE de {pc(VPS['wape'])} ({VPS['arboles']} árboles); esta reproducción local, con los mismos datos, parámetros y partición, dio {pc(xg['test']['wape'])} ({xg['arboles']} árboles). La diferencia (menos de una décima de punto) se atribuye a versiones de librerías y paralelismo; no cambia ninguna conclusión.")
    D.h2("5.4. Equilibrio entre desempeño, generalización, costo e interpretabilidad")
    sel = R["seleccion"]
    gap = lambda v: (v["test"]["wape"] - v["val"]["wape"]) * 100  # noqa: E731
    D.tabla(
        "Criterios de selección para los candidatos principales.",
        ["Modelo", "Desempeño (WAPE prueba)", "Generalización (prueba − validación)", "Costo (ajuste)", "Interpretabilidad"],
        [
            ["XGBoost", pc(xg["test"]["wape"]), f"{dec(gap(xg), 2)} pp", dec(xg["segundos"], 1) + " s", "Media: importancia y SHAP"],
            ["XGBoost + Optuna", pc(xo["test"]["wape"]), f"{dec(gap(xo), 2)} pp", f"{dec(xo['segundos'], 1)} s (+{n(xo['optuna_segundos'])} s de búsqueda)", "Media: importancia y SHAP"],
            ["Random Forest + Optuna", pc(ro["test"]["wape"]), f"{dec(gap(ro), 2)} pp", f"{dec(ro['segundos'], 1)} s (+{n(ro['optuna_segundos'])} s de búsqueda)", "Media: importancia"],
            ["Lasso", pc(lasso["test"]["wape"]), f"{dec(gap(lasso), 2)} pp", dec(lasso["segundos"], 1) + " s", "Alta: coeficientes"],
            ["ElasticNet", pc(enet["test"]["wape"]), f"{dec(gap(enet), 2)} pp", dec(enet["segundos"], 1) + " s", "Alta: coeficientes"],
        ],
        [3.6, 3.0, 3.6, 3.4, 2.6],
        size=8.6,
    )
    D.p(
        f"**Decisión.** Si el criterio fuera solo la validación, ganaría {sel['ganador']} ({pc(sel['wape_validacion'][sel['ganador']])}); en prueba queda por detrás de XGBoost sin optimizar. "
        f"Las diferencias en validación entre los cuatro mejores son de menos de 0,2 puntos porcentuales, dentro del ruido que se vio en la prueba. Se mantiene **XGBoost con parámetros por defecto** como champion: mejor WAPE en prueba, entrena en {dec(xg['segundos'], 1)} s, sin costo de búsqueda y explicable con SHAP. "
        f"**Lasso queda como alternativa simple**: pierde {dec((lasso['test']['wape'] - xg['test']['wape']) * 100, 2)} puntos porcentuales de WAPE a cambio de un modelo de {lasso['coef_total'] - lasso['coef_cero']} coeficientes que se explica en una línea."
    )
    D.p("**Advertencia metodológica.** El registro champion/challenger del proyecto promueve una versión comparando su WAPE de prueba con el del champion vigente; por tanto, entre versiones el tramo de prueba influye en la decisión. Dentro de una misma corrida la prueba no se usa para ajustar; para un control estricto habría que reservar un cuarto tramo que solo se mire una vez.")
    D.h2("5.5. Explicabilidad: importancia por ganancia y SHAP")
    D.p(
        "Se calcularon dos medidas sobre el XGBoost del tramo de prueba: la **importancia por ganancia** (cuánto reduce el error cada variable al dividir los árboles) y los **valores SHAP**, que reparten la predicción de cada fila entre las variables y cumplen aditividad exacta. "
        f"Los SHAP son los valores exactos de árbol que entrega XGBoost (pred_contribs, sin librerías adicionales) usando solo los {xg['arboles']} árboles del modelo; la suma de contribuciones más el valor base ({n(EX['valor_base'])}) reproduce la predicción con un error máximo de {dec(EX['aditividad_max_error'], 2)} atenciones."
    )
    D.figura(figs["fig_importancia_shap"], "Las diez variables con mayor contribución: ganancia (izquierda) y SHAP medio absoluto (derecha).", 15.6)
    names = list(EX["shap_share_top"])[:10]
    D.tabla(
        "Contribución de las variables principales según SHAP y ganancia.",
        ["Variable", "SHAP medio absoluto (atenciones)", "% SHAP", "% ganancia"],
        [[k, n(EX["shap_top"][k]), dec(EX["shap_share_top"][k] * 100, 1) + " %", dec(EX["ganancia_top"].get(k, 0) * 100, 1) + " %"] for k in names],
        [4.6, 5.4, 3.0, 3.2],
        align_right_from=1,
    )
    D.h3("5.5.1. Las cinco variables con mayor contribución (SHAP)")
    D.p(
        f"lag_1, roll_mean_3, ewm_mean, lag_2 y month suman el {dec(EX['shap_top5_pct'], 1)} % de la contribución; las tres primeras, el {dec(EX['shap_top3_pct'], 1)} %. "
        f"Ambas medidas coinciden en las tres primeras, pero la ganancia reparte el crédito entre ellas (lag_1 {dec(EX['ganancia_top']['lag_1'] * 100, 1)} %, roll_mean_3 {dec(EX['ganancia_top']['roll_mean_3'] * 100, 1)} %) mientras SHAP lo concentra en lag_1 ({dec(EX['shap_share_top']['lag_1'] * 100, 1)} %). "
        "La diferencia es esperable con variables tan correlacionadas, y por eso conviene leer ambas juntas. month y region aportan alrededor de 1 % cada una: el modelo apenas necesita el calendario porque el mes anterior ya contiene la estacionalidad."
    )
    D.figura(figs["fig_shap_dependencia"], "Dependencia SHAP de las tres variables principales: relación casi lineal y creciente con el nivel reciente.", 16.0)
    D.p("**Cautela.** SHAP describe cómo el modelo usa las variables, no qué causa las atenciones: que lag_1 pese tanto dice que el mejor predictor del mes es el mes anterior, no que ese mes cause el siguiente.")
    D.h2("5.6. Dónde acierta y dónde falla el modelo")
    pn = GR["por_nivel"]
    D.tabla(
        "WAPE en el tramo de prueba por nivel de establecimiento: modelo frente a naive.",
        ["Nivel", "Series", "WAPE del modelo", "WAPE del naive", "Lectura"],
        [
            [k, str(v["series"]), pc(v["wape_modelo"]), pc(v["wape_naive"]), "El modelo mejora al naive" if v["wape_modelo"] < v["wape_naive"] else "El naive mejora al modelo"]
            for k, v in pn.items()
        ],
        [2.0, 2.0, 3.6, 3.6, 5.0],
        align_right_from=1,
    )
    g5 = GR["top5_grandes"]
    D.p(
        f"De las {GR['series_evaluables']} series con atenciones reales en la prueba ({GR['series_sin_atenciones_en_test']} no tuvieron ninguna y su WAPE no está definido), el modelo supera al naive en {GR['series_donde_gana_modelo']}. "
        f"Los casos adversos importan: **{g5[0]['serie']}**, la serie más grande ({n(g5[0]['real_mensual'])} atenciones al mes), tiene WAPE de {pc(g5[0]['wape_modelo'])} frente a {pc(g5[0]['wape_naive'])} del naive; "
        f"y las series de **nivel 0** son diminutas e intermitentes (media de {n(E['por_nivel'][0]['media'])} atenciones al mes), donde el modelo tiene un error relativo enorme ({pc(pn['0']['wape_modelo'], 0)}). "
        "En volumen el nivel 0 pesa menos de 0,1 % del total, por eso casi no mueve el WAPE global, pero en una operación real conviene tratarlo con una regla aparte (por ejemplo, naive o cero)."
    )

    # ============================================================ 6
    D.h1("6. Serie temporal y forecasting (punto 8)")
    D.h2("6.1. Construcción de la serie")
    D.p(
        f"Para el análisis clásico se construyó la **serie nacional mensual** sumando las {TS['series_completas']} series que existen en los {TS['meses']} meses ({TS['rango']}); se excluyen las 13 series que nacen más tarde para que la suma no tenga saltos por altas de series. "
        "La serie conserva 2020, el año de la pandemia."
    )
    D.figura(figs["fig_serie_nacional"], "Atenciones mensuales a nivel nacional. Se marcan 2020 y los 6 meses de prueba.", 15.6)
    D.h2("6.2. Tendencia, estacionalidad y ciclos")
    an = TS["anual"]
    D.p(
        f"La descomposición STL (periodo 12) da una **fuerza de tendencia de {dec(TS['fuerza_tendencia'], 2)}** y una **fuerza estacional de {dec(TS['fuerza_estacional'], 2)}**: la serie está dominada por su tendencia y el patrón anual es débil. "
        f"El ciclo más visible es la pandemia: el total anual pasó de {n(an['2019'])} atenciones en 2019 a {n(an['2020'])} en 2020 y se recuperó hasta {n(an['2025'])} en 2025. "
        f"El índice estacional va de {dec(min(TS['indice_estacional'].values()), 1)} (diciembre) a {dec(max(TS['indice_estacional'].values()), 1)} (abril); diciembre es el mes más bajo."
    )
    D.figura(figs["fig_stl"], "Descomposición STL de la serie nacional: tendencia, estacionalidad y residuo.", 14.6)
    D.p(f"La prueba de Dickey-Fuller aumentada no rechaza la raíz unitaria en niveles (p = {dec(TS['adf_nivel_p'], 3)}) y en la serie diferenciada una vez queda en el límite (p = {dec(TS['adf_dif1_p'], 3)}). Se usó una diferenciación (d = 1) y se dejó que el criterio AIC elija los demás órdenes.")
    D.figura(figs["fig_acf_pacf"], "Autocorrelación y autocorrelación parcial de la serie diferenciada.", 15.0)
    D.h2("6.3. Partición cronológica y baselines")
    D.p("Se entrenó con 2018-01 a 2025-06 (90 meses) y se reservaron los mismos seis meses de prueba (2025-07 a 2025-12). Se compararon dos horizontes: **a 6 meses**, donde el modelo pronostica los seis meses de una vez sin ver los datos nuevos, y **a 1 mes**, donde cada predicción usa el dato real del mes anterior, que es como trabaja XGBoost. Los baselines son el naive (repetir el último mes) y el naive estacional (el mismo mes del año anterior).")
    D.h2("6.4. Modelos ARIMA y SARIMA")
    D.tabla(
        "Selección por AIC: los cinco mejores ARIMA y los tres mejores SARIMA (sobre los 90 meses de entrenamiento).",
        ["Modelo", "AIC"],
        [[x["modelo"], dec(x["aic"], 1)] for x in TS["arima_top5_aic"]] + [[x["modelo"], dec(x["aic"], 1)] for x in TS["sarima_top3_aic"]],
        [10.0, 3.0],
        align_right_from=1,
    )
    D.p(f"Se eligieron {TS['modelo_arima']} y {TS['modelo_sarima']}. Los residuos del ARIMA no muestran autocorrelación restante (Ljung-Box a 12 rezagos, p = {dec(TS['ljung_box_p_arima'], 2)}). Los valores de AIC de ARIMA y SARIMA no son comparables entre sí (los SARIMA se ajustan con diferenciación estacional).")
    m6, m1 = TS["metricas_test"], TS["metricas_test_1_mes"]
    D.tabla(
        "Pronóstico de los 6 meses de prueba, serie nacional (pronóstico a 6 meses).",
        ["Modelo", "MAE", "RMSE", "WAPE", "R²"],
        [[k, n(v["mae"]), n(v["rmse"]), pc(v["wape"]), dec(v["r2"], 3)] for k, v in m6.items()],
        [6.6, 2.4, 2.4, 2.2, 2.2],
        align_right_from=1,
    )
    D.tabla(
        "Pronóstico de los 6 meses de prueba, serie nacional (a 1 mes, con el dato real del mes anterior).",
        ["Modelo", "MAE", "RMSE", "WAPE", "R²"],
        [[k, n(v["mae"]), n(v["rmse"]), pc(v["wape"]), dec(v["r2"], 3)] for k, v in m1.items()],
        [6.6, 2.4, 2.4, 2.2, 2.2],
        align_right_from=1,
    )
    D.figura(figs["fig_pronostico"], "Pronóstico a 6 meses de ARIMA, SARIMA y naive frente a lo observado, con el intervalo de confianza del ARIMA.", 14.8)
    D.bullets(
        [
            f"**A 6 meses los modelos clásicos no ganan:** el naive estacional ({pc(m6['Naive estacional (12 meses atrás)']['wape'])}) supera a SARIMA ({pc(m6[TS['modelo_sarima']]['wape'])}) y a ARIMA ({pc(m6[TS['modelo_arima']]['wape'])}). Ninguno anticipa la caída de diciembre de 2025; el intervalo del ARIMA es tan ancho que no ayuda a decidir.",
            f"**A 1 mes la jerarquía cambia:** XGBoost, sumando sus predicciones por serie, llega a {pc(m1['XGBoost (suma de las series)']['wape'])}, mejor que SARIMA ({pc(m1[TS['modelo_sarima']]['wape'])}), ARIMA ({pc(m1[TS['modelo_arima']]['wape'])}) y naive ({pc(m1['Naive (mes anterior)']['wape'])}).",
            "**No son resultados comparables entre sí si se mezclan horizontes:** el modelo de producción pronostica un mes con la historia al día; un horizonte de 6 meses sin actualizar es una tarea más difícil.",
            "**Limitación:** 90 observaciones, un cambio de régimen en 2020 y un solo periodo de prueba de 6 meses dan conclusiones frágiles; se reportan como evidencia de este periodo, no como regla general.",
        ]
    )

    # ============================================================ 7
    D.h1("7. Capa Oro: resultados finales reproducibles (punto 9)")
    D.p("Oro reúne lo que consumen el modelo, la API, el agente y las personas. Todos los productos se regeneran con un solo comando (python main.py pipeline) o por etapas.")
    D.tabla(
        "Productos de la capa Oro.",
        ["Producto", "Ubicación", "Contenido"],
        [
            ["Tabla de variables", "datasets/processed/features.parquet", f"{n(VPS['filas_variables'])} filas × 20 variables, 2018-01 a 2025-12."],
            ["Transformador de variables", "datasets/processed/feature_engineer.joblib", "Reproduce las variables en inferencia sin fuga."],
            ["Modelo champion", "models/model.joblib y model.ubj", f"XGBoost v4, {VPS['arboles']} árboles, entrenado el {VPS['entrenado']}."],
            ["Predicciones de prueba", "models/holdout_predictions.parquet", f"{VPS['prueba']} filas con predicción, naive y naive estacional."],
            ["Registro de versiones", "models/registry/registry.json", "Versiones v1 a v4, métricas y motivo de cada decisión."],
            ["Informes por etapa", "reports/ingestion, evaluation, features, forecast, eda…", "JSON con conteos, tiempos y métricas de cada etapa."],
            ["Cubo de análisis", "datasets/raw/atenciones_cubo.parquet", "Atenciones por sexo, grupo de edad, servicio, plan y provincia."],
            ["Auditoría del agente", "reports/audit/agent_queries.jsonl", "Una línea por pregunta: fecha, herramientas, tiempo y estado."],
        ],
        [3.6, 5.6, 7.0],
        size=9,
    )
    D.tabla(
        "Registro champion/challenger de la corrida real.",
        ["Versión", "Datos", "WAPE", "Decisión"],
        [
            ["v1", "8 zips", "6,71 %", "Champion inicial; archivada al llegar v4."],
            ["v2", "—", "no menor que 6,71 %", "Rechazada: no mejora al champion (registro: 0,0671 frente a 0,0671)."],
            ["v3", "—", "no menor que 6,71 %", "Rechazada: no mejora al champion."],
            ["**v4**", "14 zips", f"**{pc(VPS['wape'])}**", "**Champion**: mejora el WAPE con todos los datos."],
        ],
        [1.8, 2.0, 3.4, 9.0],
    )

    # ============================================================ 8
    D.h1("8. Evidencias de ejecución en la VPS (punto 10)")
    D.p("El flujo se ejecuta de forma automática desde GitHub Actions hacia la VPS (Contabo). Estas son las evidencias que demuestran que el flujo corre y qué dice cada una.")
    D.tabla(
        "Evidencias y qué demuestran.",
        ["Evidencia", "Qué demuestra", "Dato verificable"],
        [
            ["Ejecución del workflow en GitHub Actions", "Que un push dispara calidad y despliegue sin pasos manuales.", f"Quality {VPS['ci_quality']}; deploy {VPS['ci_deploy']}; total {VPS['ci_total']}."],
            ["Etapas del entrenamiento en el log del job deploy", "Que se ejecutan ingesta, validación, preprocesamiento, variables, entrenamiento, evaluación y registro.", f"{n(VPS['filas_leidas'])} filas leídas; WAPE {dec(VPS['wape'] * 100, 2)} %."],
            ["docker ps en la VPS", "Que la API corre y está sana.", "Contenedor sis_mlops_api, estado healthy."],
            ["GET /health", "Que el modelo champion está cargado.", '{"status":"ok","model_loaded":true,"model_version":4}'],
            ["Informes JSON de reports/", "Trazabilidad: conteos, tiempos y métricas por etapa.", f"Entrenado el {VPS['entrenado']}."],
        ],
        [5.0, 6.4, 4.8],
        size=9,
    )
    D.captura_pendiente("GitHub Actions: ejecución exitosa del workflow sis-mlops", "Pestaña Actions del repositorio, run con los dos trabajos en verde (quality y deploy) y sus tiempos.")
    D.captura_pendiente("Terminal de la VPS: docker ps y /health", "Ejecutar: docker ps --format 'table {{.Names}}\\t{{.Status}}' y curl -s http://127.0.0.1:8010/health. Ocultar cualquier contraseña antes de capturar.")
    D.captura_pendiente("Visualizador del flujo (vista Arquitectura y vista Entrenamiento)", "Abrir http://127.0.0.1:8011/flow con el túnel SSH activo, una vez desplegada la última versión.")

    # ============================================================ 9
    D.h1("9. Gobierno de datos, pruebas integrales y agente")
    D.p("Esta sección responde a lo que el docente pidió para una propuesta de producción real: gobierno de datos, pruebas integrales, reintentos y manejo de errores.")
    D.h2("9.1. Gobierno de datos")
    D.tabla(
        "Controles de gobierno de datos y dónde se comprueban.",
        ["Control", "Qué se implementó", "Dónde"],
        [
            ["Linaje", f"Del zip de origen al champion: {VPS['archivos']} archivos → {n(VPS['filas_leidas'])} filas → {n(VPS['filas_mensuales'])} mensuales → {n(VPS['filas_variables'])} filas de variables → v4. Cada informe guarda archivos leídos y conteos.", "reports/ingestion, reports/features"],
            ["Calidad", "11 reglas automáticas; 10 detienen el pipeline.", "data/validation.py, reports/validation"],
            ["Diccionario de datos", "Columnas, definición de serie y estadísticos del cubo.", "docs/DICCIONARIO_DATOS.md"],
            ["Decisiones sobre el modelo", "Un challenger solo se promueve si baja el WAPE; cada decisión guarda su motivo.", "models/registry/registry.json"],
            ["Deriva", "Cálculo PSI y KS entre periodos (comando monitor).", "monitoring/"],
            ["Auditoría y secretos", "Cada pregunta al agente se registra sin guardar claves; las claves viven en .env y en los secretos de GitHub.", "assistant/audit.py"],
            ["Datos personales", "El CSV contiene conteos agregados; sus columnas no incluyen nombres ni documentos de personas.", "docs/DICCIONARIO_DATOS.md"],
        ],
        [3.4, 9.4, 3.4],
        size=9,
    )
    D.p("**Pendiente de gobierno** (se declara, no se oculta): la deriva se calcula pero el despliegue no la ejecuta; hay una sola clave compartida y ningún rol de usuario; la retención de la auditoría no está definida; no existe un responsable formal del dato.")
    D.h2("9.2. Pruebas integrales")
    D.tabla(
        "Pruebas por nivel: de la más barata a la más cercana a producción.",
        ["Nivel", "Qué comprueba", "Cuándo corre"],
        [
            ["1. Estática", "Estilo y errores (ruff) y tipos (mypy).", "Cada push (job quality)."],
            ["2. Unitarias", "Normalización de nombres, ingesta parquet y CSV, cubo, reglas de validación, preprocesamiento, predicción.", "Cada push."],
            ["3. Integración", "Pipeline completo y por etapas; la validación fallida detiene el pipeline; un segundo entrenamiento no destrona a un champion mejor; API (salud, predicción, 503 sin modelo, clave); agente con LLM simulado (auditoría, caché, respaldo).", "Cada push."],
            ["4. Humo en vivo", "Modelo champion, pronóstico de prueba, historia, cubo, validación y deriva contra lo desplegado; opcionalmente RAG y una llamada real al LLM.", "Botón «Ejecutar pruebas» de /ops."],
            ["5. Verificación del despliegue", "Contenedor arriba y /health con model_loaded en verdadero (hasta 30 intentos cada 3 s).", "Último paso del job deploy."],
        ],
        [3.2, 9.6, 3.4],
        size=9,
    )
    D.p("La suite automática tiene 91 casos y pasa en unos 2 a 4 minutos. El despliegue depende de que el trabajo de calidad pase (needs: quality). **No cubre:** el LLM real de forma automática (solo con el humo en vivo), pruebas de carga ni reintento automático de etapas; si una etapa falla se corrige y se relanza el job.")
    D.h2("9.3. Agente con RAG y herramientas")
    D.p("Un agente (modelo de lenguaje con herramientas) responde preguntas en español sobre las atenciones. Decide qué herramienta usar, y la pantalla dibuja los resultados estructurados como barras y tablas.")
    D.tabla(
        "Herramientas del agente.",
        ["Herramienta", "Para qué sirve"],
        [
            ["consultar_historico", "Totales históricos con participación, variación anual, CAGR, concentración e índice estacional; por año, mes, región, nivel, sexo, edad, servicio, plan o provincia."],
            ["cuadro_estadistico", "Cuadro cruzado (por ejemplo, año por sexo) con totales y porcentaje por fila, descargable en CSV."],
            ["pronosticar_atenciones", "Pronóstico con el modelo champion para uno a doce meses."],
            ["optimizar_asignacion", "Reparte profesionales entre regiones y niveles para minimizar la demanda no cubierta y lo compara con un reparto proporcional."],
            ["buscar_documentos", "Búsqueda en los documentos indexados (RAG) con la fuente de cada fragmento."],
        ],
        [4.4, 11.8],
        size=9,
    )
    D.bullets(
        [
            "**Reintento y errores:** reintentos con espera creciente ante saturación del proveedor, tope de 20 s por llamada, modelo de respaldo y caché de respuestas repetidas; la API traduce las fallas a mensajes legibles (401, 422, 503) y el chat nunca se queda colgado.",
            "**Modelo de lenguaje:** Gemini (capa gratuita de Google AI Studio) mediante una interfaz compatible con OpenAI; el adaptador también soporta la API de Claude cambiando la configuración. La capa gratuita puede tardar o saturarse (503), y el sistema lo muestra con un mensaje claro.",
            "**Visualizador del flujo (/flow):** una página con la arquitectura animada, las capas medallón, el entrenamiento, gobierno de datos, pruebas integrales, el chat y el guion de la exposición.",
            "**Estado:** las herramientas de cuadros estadísticos, los indicadores de contexto y la página /flow están implementados y probados en el repositorio; llegan a la VPS con el siguiente despliegue.",
        ]
    )
    D.captura_pendiente("Chat: pregunta del usuario con cuadro estadístico", "Pedir «Hazme un cuadro de atenciones por año y sexo» en /flow (vista Chat con el agente) y capturar la tabla con el botón de descarga.")

    # ============================================================ 10
    D.h1("10. Conclusiones técnicas y de negocio")
    D.h2("10.1. Respuesta a la pregunta central")
    D.bullets(
        [
            f"**Predicción:** XGBoost con parámetros por defecto pronostica el mes siguiente con un WAPE de {pc(VPS['wape'])} en la VPS ({pc(xg['test']['wape'])} en la reproducción), {dec(VPS['mejora'], 1)} % mejor que el naive, con R² de {dec(VPS['r2'], 3)}.",
            f"**Regularización:** Lasso y ElasticNet alcanzan {pc(lasso['test']['wape'])}, conservando solo {lasso['coef_total'] - lasso['coef_cero']} de {lasso['coef_total']} coeficientes: una alternativa simple y casi igual de buena.",
            f"**Complejidad:** Random Forest y la búsqueda con Optuna no superaron a XGBoost sin optimizar en prueba; más complejidad no garantizó más precisión.",
            f"**Explicabilidad:** el modelo se apoya en el pasado reciente (lag_1, roll_mean_3, ewm_mean: {dec(EX['shap_top3_pct'], 1)} % de SHAP), no en el calendario.",
            f"**Serie temporal:** a 6 meses el naive estacional superó a ARIMA y SARIMA; a 1 mes, XGBoost fue el mejor ({pc(m1['XGBoost (suma de las series)']['wape'])} frente a {pc(m1[TS['modelo_sarima']]['wape'])} de SARIMA).",
        ]
    )
    D.h2("10.2. Conclusiones de negocio")
    D.bullets(
        [
            "Con un error de unas 5 atenciones por cada 100, el pronóstico sirve para planificar personal por región y nivel con un mes de anticipación, y el optimizador traduce ese pronóstico en un reparto de profesionales.",
            "El agente reduce la barrera de uso: una persona sin conocimientos técnicos consulta el histórico, pide cuadros y obtiene pronósticos con lenguaje natural, con cada consulta auditada.",
            "El flujo automático (push → calidad → entrenamiento → registro → API) hace que cada cambio sea reproducible y que ningún modelo peor reemplace al champion.",
        ]
    )
    D.h2("10.3. Limitaciones y mejoras identificadas")
    D.bullets(
        [
            "**Lima Metropolitana nivel I** (la serie más grande) y varias series grandes de nivel III: el naive supera al modelo. Mejora: modelos por segmento o una regla híbrida.",
            "**Series de nivel 0:** intermitentes y de volumen mínimo; conviene excluirlas del modelo y tratarlas con una regla simple.",
            "**Selección de modelos:** la promoción entre versiones usa el WAPE de prueba; reservar un tramo adicional evitaría esa influencia. Optuna no mejoró la prueba: usar más validación o parar antes.",
            "**Un solo periodo de prueba de 6 meses** y el efecto de la pandemia en la serie: validar con varios cortes (backtesting) antes de generalizar.",
            "**Horizonte:** el modelo pronostica un mes; para horizontes largos hace falta pronóstico recursivo o modelos directos y su evaluación.",
            "**Operación:** ejecutar el monitoreo de deriva en el despliegue, definir retención de auditoría, autenticación con roles y pruebas de carga; el LLM gratuito es lento y puede saturarse.",
        ]
    )

    # ============================================================ 11
    D.h1("11. Matriz de cumplimiento de la rúbrica")
    D.tabla(
        "Correspondencia entre los criterios del docente y las secciones de evidencia.",
        ["Criterio del profesor", "Puntos", "Sección de evidencia"],
        [
            ["Medallion e inmutabilidad", "1", "2 y 7"],
            ["EDA, calidad y Silver (Plata)", "3", "3"],
            ["Regresión y regularización", "3", "4"],
            ["Random Forest y XGBoost", "3", "5.1 y 5.3"],
            ["Optimización y selección", "2", "5.2 y 5.4"],
            ["Explicabilidad", "2", "5.5 y 5.6"],
            ["Forecasting temporal", "3", "6"],
            ["Gold (Oro) y VPS", "1", "7 y 8"],
            ["Informe y reproducibilidad", "2", "1 a 12; anexos"],
            ["**Total**", "**20**", ""],
        ],
        [8.0, 2.2, 6.0],
        align_right_from=1,
    )
    D.p("Adicionalmente, la sección 9 cubre lo pedido para la exposición: gobierno de datos, pruebas integrales, reintentos y manejo de errores, y el agente con RAG.")

    # ============================================================ 12
    D.h1("12. Reproducibilidad y anexos")
    D.p("**Código.** Repositorio público en GitHub (rodriguezrandy/ANALITICA-DATOS), carpeta sis-mlops. El flujo completo se ejecuta con `python main.py pipeline`; las etapas con `ingest`, `validate`, `preprocess`, `features`, `train`, `evaluate` y `register`; la API con `serve`.")
    D.p("**Este informe.** Las cifras de las secciones 3 a 6 las produce `scripts/analisis_informe.py` sobre la tabla de variables de la última corrida de la VPS (mismas semillas y la misma partición); el documento lo arma `scripts/construir_informe.py` a partir de `resultados.json`. Dependencias extra: `requirements-informe.txt` (statsmodels y python-docx).")
    D.p("**Entorno.** Contenedor Python 3.12 en la VPS; análisis local con Python 3.14, scikit-learn 1.9, XGBoost 3.4, statsmodels 0.15 y Optuna 5.1. Los resultados locales y de la VPS difieren en décimas de punto por versiones y paralelismo (sección 5.3).")
    D.p("Los registros y gráficos se extrajeron de ejecuciones ya hechas; el entrenamiento de producción no se repitió para elaborar este informe. Fuente de datos: datos abiertos de atenciones del SIS (OPENDATA_DS_01), almacenados en MinIO.")
    d.add_heading("Anexo técnico: extractos de código", level=1)
    anexos = [
        ("A. Partición cronológica", repo / "src/sis_mlops/training/split.py", "def temporal_split", None, 22),
        ("B. Entrenamiento de XGBoost con parada temprana", repo / "src/sis_mlops/training/trainer.py", "class XGBoostStrategy", "    def refit(", 26),
        ("C. Función objetivo de Optuna (validación cruzada de ventana expansiva)", repo / "src/sis_mlops/training/optimization.py", "        def objective(", "        optuna.logging", 14),
        ("D. Valores SHAP exactos de árbol", repo / "scripts/analisis_informe.py", "    # Solo los árboles que usa el modelo", "    mean_abs =", 8),
        ("E. Selección de ARIMA por AIC", repo / "scripts/analisis_informe.py", "    for p in range(4):", "    cands.sort", 12),
    ]
    for titulo, ruta, ini, fin, mx in anexos:
        D.evidencia(titulo, extracto(ruta, ini, fin, mx))
    D.h2("Capturas que el equipo debe pegar antes de entregar")
    D.bullets(
        [
            "Sección 2: listado de MinIO con los 14 zips.",
            "Sección 8: ejecución del workflow en GitHub Actions (quality y deploy en verde).",
            "Sección 8: docker ps y /health en la VPS (ocultar contraseñas).",
            "Sección 8: visualizador /flow (arquitectura y entrenamiento).",
            "Sección 9.3: chat con un cuadro estadístico.",
            "Portada: completar la lista de integrantes.",
        ]
    )
    out = Path(a.salida)
    out.parent.mkdir(parents=True, exist_ok=True)
    d.core_properties.title = "Informe técnico del proyecto final: pronóstico de atenciones del SIS con MLOps, RAG y agente"
    d.core_properties.author = "Randy Rodriguez Flores"
    d.save(out)
    print("Informe escrito en", out, "| tablas:", D.tabla_n, "| figuras:", D.figura_n)


if __name__ == "__main__":
    main()
