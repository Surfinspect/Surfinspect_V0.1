"""Automated inspection report generator (PDF via ReportLab, CSV, and JSON)."""

from __future__ import annotations

import csv
import io
import json
from datetime import datetime, timezone

from PIL import Image, ImageDraw
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    Image as RLImage,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from app.core.config import Settings
from app.db.models import InspectionImage, InspectionRun
from app.schemas.common import DECISION_SUPPORT_DISCLAIMER
from app.services.serializers import serialize_image, serialize_run_detail
from app.services.storage import LocalStorageBackend

PDF_COLORS = {
    "accent": colors.HexColor("#1A5F7A"),
    "ink": colors.HexColor("#1F2933"),
    "muted": colors.HexColor("#52606D"),
    "border": colors.HexColor("#D9E2EC"),
    "bg": colors.HexColor("#F3F5F7"),
    "severe": colors.HexColor("#B42318"),
    "moderate": colors.HexColor("#B54708"),
    "minor": colors.HexColor("#1A5F7A"),
    "none": colors.HexColor("#067647"),
}


def _render_annotated_preview(
    image: InspectionImage,
    storage: LocalStorageBackend,
    max_width_px: int = 560,
) -> bytes | None:
    try:
        src_path = storage.resolve_key(image.storage_key)
        with Image.open(src_path) as base_img:
            canvas = base_img.convert("RGBA")
            # Composite anomaly heatmap if available
            for out in image.model_outputs:
                if out.heatmap_key and storage.exists(out.heatmap_key) and not (out.meta_json or {}).get("is_panel_figure"):
                    hm_path = storage.resolve_key(out.heatmap_key)
                    with Image.open(hm_path) as hm:
                        hm_rgba = hm.convert("RGBA").resize(canvas.size, Image.Resampling.BILINEAR)
                        canvas = Image.alpha_composite(canvas, hm_rgba)
                    break

            draw = ImageDraw.Draw(canvas)
            for out in image.model_outputs:
                for det in out.detections:
                    color = (180, 35, 24, 255) if det.low_confidence else (26, 95, 122, 255)
                    draw.rectangle([det.x1, det.y1, det.x2, det.y2], outline=color, width=3)
                    label = f"{det.class_name} {det.confidence:.2f}"
                    tx = max(2, int(det.x1))
                    ty = max(2, int(det.y1) - 14)
                    draw.rectangle([tx, ty, tx + len(label) * 7, ty + 14], fill=color)
                    draw.text((tx + 3, ty + 1), label, fill=(255, 255, 255, 255))

            rgb = canvas.convert("RGB")
            if rgb.width > max_width_px:
                ratio = max_width_px / float(rgb.width)
                rgb = rgb.resize((max_width_px, max(60, int(rgb.height * ratio))), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            rgb.save(buf, format="JPEG", quality=88)
            return buf.getvalue()
    except Exception:
        return None


def generate_json_report(
    run: InspectionRun,
    images: list[InspectionImage],
    settings: Settings,
) -> tuple[bytes, str]:
    payload = serialize_run_detail(run, settings).model_dump(mode="json")
    if len(images) == 1 and len(run.images) != 1:
        payload["images"] = [serialize_image(images[0], settings).model_dump(mode="json")]
    payload["generated_at"] = datetime.now(timezone.utc).isoformat()
    filename = f"surfinspect_report_{run.id[:8]}.json"
    return json.dumps(payload, indent=2).encode("utf-8"), filename


def generate_csv_report(
    run: InspectionRun,
    images: list[InspectionImage],
) -> tuple[bytes, str]:
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow([
        "run_id",
        "image_id",
        "filename",
        "status",
        "severity_level",
        "affected_area_pct",
        "quality_score",
        "needs_human_review",
        "review_status",
        "model_id",
        "model_version",
        "defect_class",
        "confidence",
        "bbox_x1_y1_x2_y2",
        "anomaly_score",
        "anomaly_threshold",
        "is_anomalous",
        "processing_time_ms",
    ])
    for img in images:
        if not img.model_outputs:
            writer.writerow([
                run.id, img.id, img.filename, img.status, img.severity_level,
                img.affected_area_pct, img.quality_score, img.needs_human_review,
                img.review_status, "", "", "", "", "", "", "", "", img.processing_time_ms,
            ])
            continue
        for out in img.model_outputs:
            if out.detections:
                for det in out.detections:
                    writer.writerow([
                        run.id, img.id, img.filename, img.status, img.severity_level,
                        img.affected_area_pct, img.quality_score, img.needs_human_review,
                        img.review_status, out.model_id, out.model_version, det.class_name,
                        round(det.confidence, 4),
                        f"[{det.x1:.1f}, {det.y1:.1f}, {det.x2:.1f}, {det.y2:.1f}]",
                        out.anomaly_score, out.anomaly_threshold, out.is_anomalous,
                        img.processing_time_ms,
                    ])
            else:
                writer.writerow([
                    run.id, img.id, img.filename, img.status, img.severity_level,
                    img.affected_area_pct, img.quality_score, img.needs_human_review,
                    img.review_status, out.model_id, out.model_version, "", "", "",
                    out.anomaly_score, out.anomaly_threshold, out.is_anomalous,
                    img.processing_time_ms,
                ])
    filename = f"surfinspect_report_{run.id[:8]}.csv"
    return buf.getvalue().encode("utf-8"), filename


def generate_pdf_report(
    run: InspectionRun,
    images: list[InspectionImage],
    storage: LocalStorageBackend,
) -> tuple[bytes, str]:
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=16 * mm,
        rightMargin=16 * mm,
        topMargin=16 * mm,
        bottomMargin=16 * mm,
        title=f"SurfInspect Report {run.id[:8]}",
    )
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "SurfTitle",
        parent=styles["Heading1"],
        fontName="Helvetica-Bold",
        fontSize=18,
        textColor=PDF_COLORS["ink"],
        spaceAfter=4,
    )
    subtitle_style = ParagraphStyle(
        "SurfSubtitle",
        parent=styles["Normal"],
        fontSize=9.5,
        textColor=PDF_COLORS["muted"],
        spaceAfter=10,
    )
    section_style = ParagraphStyle(
        "SurfSection",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=12,
        textColor=PDF_COLORS["accent"],
        spaceBefore=12,
        spaceAfter=6,
    )
    body_style = ParagraphStyle(
        "SurfBody",
        parent=styles["Normal"],
        fontSize=9,
        textColor=PDF_COLORS["ink"],
        leading=13,
    )
    note_style = ParagraphStyle(
        "SurfNote",
        parent=styles["Normal"],
        fontSize=8,
        textColor=PDF_COLORS["muted"],
        leading=11,
    )

    story = []
    story.append(Paragraph("SurfInspect surface inspection report", title_style))
    generated_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    story.append(
        Paragraph(
            f"Run ID: {run.id[:12]}  |  Generated: {generated_str}  |  Status: {run.status}",
            subtitle_style,
        )
    )

    summary = run.summary_json or {}
    kpi_data = [
        ["Images inspected", "Defect images", "Anomalies flagged", "Review required", "Avg quality score"],
        [
            str(len(images)),
            str(summary.get("defect_images", 0)),
            str(summary.get("anomalous_images", 0)),
            str(summary.get("review_flagged_images", 0)),
            f"{summary['avg_quality_score']:.1f} / 100"
            if summary.get("avg_quality_score") is not None
            else "N/A",
        ],
    ]
    kpi_table = Table(kpi_data, colWidths=[35 * mm] * 5)
    kpi_table.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), PDF_COLORS["bg"]),
            ("TEXTCOLOR", (0, 0), (-1, 0), PDF_COLORS["muted"]),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, 0), 8),
            ("FONTNAME", (0, 1), (-1, 1), "Helvetica-Bold"),
            ("FONTSIZE", (0, 1), (-1, 1), 11),
            ("TEXTCOLOR", (0, 1), (-1, 1), PDF_COLORS["ink"]),
            ("ALIGN", (0, 0), (-1, -1), "LEFT"),
            ("BOX", (0, 0), (-1, -1), 0.6, PDF_COLORS["border"]),
            ("INNERGRID", (0, 0), (-1, -1), 0.4, PDF_COLORS["border"]),
            ("TOPPADDING", (0, 0), (-1, -1), 6),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ("LEFTPADDING", (0, 0), (-1, -1), 7),
        ])
    )
    story.append(kpi_table)
    story.append(Spacer(1, 6))
    story.append(
        Paragraph(
            f"Models executed: {', '.join(run.selected_models_json or []) or 'None'}",
            body_style,
        )
    )
    story.append(Spacer(1, 4))
    story.append(Paragraph(DECISION_SUPPORT_DISCLAIMER, note_style))

    story.append(Paragraph("Image inspection findings", section_style))

    for img in images:
        story.append(
            Paragraph(
                f"<b>{img.filename}</b> — Severity: {img.severity_level.capitalize()} | "
                f"Quality score: {f'{img.quality_score:.1f}' if img.quality_score is not None else 'N/A'} | "
                f"Review: {'Required' if img.needs_human_review else 'Standard'} ({img.review_status})",
                body_style,
            )
        )
        story.append(Spacer(1, 3))

        preview = _render_annotated_preview(img, storage)
        if preview is not None:
            rl_img = RLImage(io.BytesIO(preview))
            aspect = img.height / float(max(1, img.width))
            disp_w = min(110 * mm, 175 * mm)
            disp_h = min(75 * mm, disp_w * aspect)
            rl_img.drawWidth = disp_h / aspect if aspect > 0 and disp_h == 75 * mm else disp_w
            rl_img.drawHeight = disp_h
            story.append(rl_img)
            story.append(Spacer(1, 3))

        rows = [["Model", "Finding", "Score / Conf", "Severity / Flag", "Details"]]
        for out in img.model_outputs:
            if out.detections:
                for det in out.detections:
                    rows.append([
                        out.model_id,
                        det.class_name,
                        f"{det.confidence:.3f}",
                        det.severity_level,
                        f"[{det.x1:.0f}, {det.y1:.0f}, {det.x2:.0f}, {det.y2:.0f}]"
                        + (" (low conf)" if det.low_confidence else ""),
                    ])
            elif out.family == "unsupervised_anomaly":
                score_s = f"{out.anomaly_score:.4f}" if out.anomaly_score is not None else "N/A"
                thr_s = f"{out.anomaly_threshold:.4f}" if out.anomaly_threshold is not None else "N/A"
                flag_s = "Anomalous" if out.is_anomalous else ("Normal" if out.is_anomalous is False else "Scored")
                rows.append([
                    out.model_id,
                    "Anomaly check",
                    score_s,
                    flag_s,
                    f"Threshold: {thr_s}",
                ])
            elif out.status == "error":
                rows.append([out.model_id, "Error", "—", "error", (out.error_message or "")[:60]])
            else:
                rows.append([out.model_id, "No defects detected", "—", "none", "Clean surface"])

        table = Table(rows, colWidths=[38 * mm, 36 * mm, 24 * mm, 28 * mm, 49 * mm])
        table.setStyle(
            TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), PDF_COLORS["bg"]),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 7.8),
                ("TEXTCOLOR", (0, 0), (-1, -1), PDF_COLORS["ink"]),
                ("BOX", (0, 0), (-1, -1), 0.5, PDF_COLORS["border"]),
                ("INNERGRID", (0, 0), (-1, -1), 0.35, PDF_COLORS["border"]),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
            ])
        )
        story.append(table)
        story.append(Spacer(1, 10))

    doc.build(story)
    filename = f"surfinspect_report_{run.id[:8]}.pdf"
    return buf.getvalue(), filename
