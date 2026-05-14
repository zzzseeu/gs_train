from __future__ import annotations

import shutil
from pathlib import Path

import pandas as pd
from jinja2 import Environment, FileSystemLoader, select_autoescape

from gs_train.reporting.builders import TrainingReport
from gs_train.reporting.plots import write_feature_importance_bar, write_prediction_scatter


TEMPLATE_DIR = Path(__file__).resolve().parent.parent / "templates"


def _copy_gallery_image(source_path: str | Path, destination_dir: Path) -> Path:
    source = Path(source_path)
    destination_dir.mkdir(parents=True, exist_ok=True)
    destination = destination_dir / source.name
    shutil.copy2(source, destination)
    return destination


def render_training_report(report: TrainingReport, output_dir: str | Path) -> Path:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    figures_dir = output_path / "assets" / "figures"
    generated_figures: list[dict] = []

    scatter_path = write_prediction_scatter(
        predictions_df=report.predictions_df,
        output_path=figures_dir / "observed_vs_predicted.png",
    )
    if scatter_path is not None:
        generated_figures.append(
            {
                "title": "Observed vs Predicted",
                "path": str(scatter_path.relative_to(output_path)),
                "group": "generated",
            }
        )

    feature_importance_df = pd.DataFrame(report.feature_importance_rows) if report.feature_importance_available else pd.DataFrame()
    feature_importance_path = write_feature_importance_bar(
        feature_importance_df=feature_importance_df,
        output_path=figures_dir / "feature_importance_top30.png",
        top_n=30,
    )
    if feature_importance_path is not None:
        generated_figures.append(
            {
                "title": "Feature Importance Top 30",
                "path": str(feature_importance_path.relative_to(output_path)),
                "group": "generated",
            }
        )

    artifact_gallery: list[dict] = []
    for artifact in report.artifact_gallery:
        copied = _copy_gallery_image(artifact["source_path"], output_path / "assets" / "artifacts")
        artifact_gallery.append(
            {
                "title": artifact["title"],
                "path": str(copied.relative_to(output_path)),
                "group": "artifact",
            }
        )

    report.generated_figures = generated_figures

    css_source = TEMPLATE_DIR / "report.css"
    css_target = output_path / "assets" / "report.css"
    css_target.parent.mkdir(parents=True, exist_ok=True)
    css_target.write_text(css_source.read_text(encoding="utf-8"), encoding="utf-8")

    env = Environment(
        loader=FileSystemLoader(str(TEMPLATE_DIR)),
        autoescape=select_autoescape(["html", "xml"]),
    )
    template = env.get_template("training_report.html.j2")
    html = template.render(
        report=report,
        generated_figures=generated_figures,
        artifact_gallery=artifact_gallery,
        css_path=str(css_target.relative_to(output_path)),
    )

    html_path = output_path / "training_report.html"
    html_path.write_text(html, encoding="utf-8")
    return html_path



def export_pdf_report(html_path: str | Path):
    html_file = Path(html_path)
    try:
        from weasyprint import HTML
    except ImportError:
        return None
    pdf_path = html_file.with_suffix(".pdf")
    HTML(filename=str(html_file)).write_pdf(str(pdf_path))
    return pdf_path
