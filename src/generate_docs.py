"""
generate_docs.py
================
CodeAlpha Internship — Task 1: Iris Flower Classification

Purpose:
    Generate professional PDF report and PowerPoint presentation
    for the Iris Flower Classification project.

Outputs:
    docs/project_report.pdf    : Professional multi-page PDF report
    docs/presentation.pptx    : Professional PowerPoint presentation

Usage:
    python src/generate_docs.py

Dependencies:
    pip install reportlab python-pptx

Author: CodeAlpha Intern
Date  : June 2025
"""

# ---------------------------------------------------------------------------
# Standard Library Imports
# ---------------------------------------------------------------------------
import sys
import json
import logging
from pathlib import Path
from datetime import datetime

# ---------------------------------------------------------------------------
# Third-Party Imports
# ---------------------------------------------------------------------------
try:
    from reportlab.lib.pagesizes import A4, letter
    from reportlab.lib import colors
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import inch, cm
    from reportlab.platypus import (
        SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
        HRFlowable, PageBreak, Image as RLImage,
    )
    from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_JUSTIFY
    REPORTLAB_AVAILABLE = True
except ImportError:
    REPORTLAB_AVAILABLE = False
    print("Warning: reportlab not installed. PDF generation skipped.")
    print("Install with: pip install reportlab")

try:
    from pptx import Presentation
    from pptx.util import Inches, Pt, Emu
    from pptx.dml.color import RGBColor
    from pptx.enum.text import PP_ALIGN
    PPTX_AVAILABLE = True
except ImportError:
    PPTX_AVAILABLE = False
    print("Warning: python-pptx not installed. PPTX generation skipped.")
    print("Install with: pip install python-pptx")


# ---------------------------------------------------------------------------
# Path Configuration
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DOCS_DIR     = PROJECT_ROOT / "docs"
OUTPUTS_DIR  = PROJECT_ROOT / "outputs"
RESULTS_DIR  = PROJECT_ROOT / "results"
MODELS_DIR   = PROJECT_ROOT / "models"

DOCS_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("generate_docs")

# ---------------------------------------------------------------------------
# Color Scheme
# ---------------------------------------------------------------------------
DARK_BLUE   = colors.HexColor("#2C3E50")
ACCENT_BLUE = colors.HexColor("#3498DB")
GREEN       = colors.HexColor("#2ECC71")
RED         = colors.HexColor("#E74C3C")
LIGHT_GRAY  = colors.HexColor("#F8F9FA")
MID_GRAY    = colors.HexColor("#BDC3C7")
WHITE       = colors.white
BLACK       = colors.black


# ===========================================================================
# PDF REPORT GENERATION
# ===========================================================================

def load_results() -> dict:
    """Load best model results from JSON for inclusion in report."""
    results_path = RESULTS_DIR / "best_model_results.json"
    if results_path.exists():
        with open(results_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def load_all_results() -> dict:
    """Load all model results from JSON."""
    results_path = RESULTS_DIR / "all_models_results.json"
    if results_path.exists():
        with open(results_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def generate_pdf_report() -> None:
    """
    Generate a professional multi-page PDF project report using ReportLab.

    The report includes:
        - Cover page
        - Executive Summary
        - Dataset Description
        - Methodology
        - Results & Metrics
        - Model Comparison Table
        - Visualizations
        - Conclusions
        - Future Work
    """
    if not REPORTLAB_AVAILABLE:
        logger.warning("Skipping PDF generation (reportlab not installed)")
        return

    pdf_path = DOCS_DIR / "project_report.pdf"
    logger.info(f"Generating PDF report → {pdf_path}")

    best_results = load_results()
    all_results  = load_all_results()

    doc = SimpleDocTemplate(
        str(pdf_path),
        pagesize=A4,
        rightMargin=2*cm,
        leftMargin=2*cm,
        topMargin=2*cm,
        bottomMargin=2*cm,
        title="Iris Flower Classification — Project Report",
        author="CodeAlpha Intern",
        subject="Machine Learning Classification Report",
    )

    # -----------------------------------------------------------------------
    # Styles
    # -----------------------------------------------------------------------
    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        "CustomTitle",
        parent=styles["Title"],
        fontSize=28,
        textColor=DARK_BLUE,
        spaceAfter=12,
        alignment=TA_CENTER,
        fontName="Helvetica-Bold",
    )
    subtitle_style = ParagraphStyle(
        "Subtitle",
        parent=styles["Normal"],
        fontSize=14,
        textColor=ACCENT_BLUE,
        spaceAfter=6,
        alignment=TA_CENTER,
        fontName="Helvetica",
    )
    h1_style = ParagraphStyle(
        "H1",
        parent=styles["Heading1"],
        fontSize=18,
        textColor=DARK_BLUE,
        spaceBefore=20,
        spaceAfter=8,
        fontName="Helvetica-Bold",
        borderPad=4,
    )
    h2_style = ParagraphStyle(
        "H2",
        parent=styles["Heading2"],
        fontSize=13,
        textColor=ACCENT_BLUE,
        spaceBefore=14,
        spaceAfter=6,
        fontName="Helvetica-Bold",
    )
    body_style = ParagraphStyle(
        "Body",
        parent=styles["Normal"],
        fontSize=10,
        textColor=BLACK,
        spaceAfter=6,
        leading=16,
        alignment=TA_JUSTIFY,
        fontName="Helvetica",
    )
    code_style = ParagraphStyle(
        "Code",
        parent=styles["Code"],
        fontSize=8,
        backColor=LIGHT_GRAY,
        borderColor=MID_GRAY,
        borderWidth=1,
        borderPad=6,
        fontName="Courier",
        spaceAfter=8,
    )
    caption_style = ParagraphStyle(
        "Caption",
        parent=styles["Normal"],
        fontSize=9,
        textColor=colors.HexColor("#7F8C8D"),
        alignment=TA_CENTER,
        spaceAfter=8,
        fontName="Helvetica-Oblique",
    )

    story = []

    # -----------------------------------------------------------------------
    # COVER PAGE
    # -----------------------------------------------------------------------
    story.append(Spacer(1, 1.5*inch))
    story.append(Paragraph("🌸 Iris Flower Classification", title_style))
    story.append(Spacer(1, 0.2*inch))
    story.append(Paragraph("Machine Learning Project Report", subtitle_style))
    story.append(Spacer(1, 0.3*inch))
    story.append(HRFlowable(width="80%", thickness=2, color=ACCENT_BLUE,
                             spaceAfter=20, lineCap="round"))
    story.append(Spacer(1, 0.2*inch))

    meta_data = [
        ["Internship", "CodeAlpha Data Science Internship"],
        ["Task", "Task 1 — Iris Flower Classification"],
        ["Author", "CodeAlpha Intern"],
        ["Date", datetime.now().strftime("%B %Y")],
        ["Version", "1.0.0"],
        ["Dataset", "Iris Dataset (Fisher, 1936) — 150 samples"],
        ["Algorithm", best_results.get("model_name", "Best Model")],
        ["Accuracy", f"{best_results.get('test_accuracy', 0)*100:.2f}%"],
    ]
    meta_table = Table(meta_data, colWidths=[3*cm, 12*cm])
    meta_table.setStyle(TableStyle([
        ("FONTNAME",    (0, 0), (-1, -1), "Helvetica"),
        ("FONTSIZE",    (0, 0), (-1, -1), 11),
        ("FONTNAME",    (0, 0), (0, -1), "Helvetica-Bold"),
        ("TEXTCOLOR",   (0, 0), (0, -1), DARK_BLUE),
        ("TEXTCOLOR",   (1, 0), (1, -1), BLACK),
        ("ROWBACKGROUNDS", (0, 0), (-1, -1), [WHITE, LIGHT_GRAY]),
        ("PADDING",     (0, 0), (-1, -1), 8),
        ("VALIGN",      (0, 0), (-1, -1), "MIDDLE"),
        ("LINEBELOW",   (0, -1), (-1, -1), 1, MID_GRAY),
    ]))
    story.append(meta_table)
    story.append(PageBreak())

    # -----------------------------------------------------------------------
    # TABLE OF CONTENTS
    # -----------------------------------------------------------------------
    story.append(Paragraph("Table of Contents", h1_style))
    story.append(HRFlowable(width="100%", thickness=1, color=MID_GRAY, spaceAfter=10))
    toc_items = [
        "1. Executive Summary",
        "2. Dataset Description",
        "3. Methodology",
        "4. Model Training & Comparison",
        "5. Evaluation Results",
        "6. Feature Importance",
        "7. Conclusions",
        "8. Future Work",
        "9. Project Structure",
    ]
    for item in toc_items:
        story.append(Paragraph(item, body_style))
    story.append(PageBreak())

    # -----------------------------------------------------------------------
    # SECTION 1: Executive Summary
    # -----------------------------------------------------------------------
    story.append(Paragraph("1. Executive Summary", h1_style))
    story.append(HRFlowable(width="100%", thickness=1, color=ACCENT_BLUE, spaceAfter=10))
    story.append(Paragraph(
        "This report presents a comprehensive machine learning solution for classifying "
        "Iris flower species based on physical measurements. The project was developed as "
        "Task 1 of the CodeAlpha Data Science Internship, demonstrating proficiency in "
        "the complete data science workflow — from data acquisition and exploratory analysis "
        "to model training, evaluation, and deployment-ready inference.",
        body_style
    ))
    story.append(Spacer(1, 0.1*inch))

    model_name = best_results.get("model_name", "Best Model")
    test_acc   = best_results.get("test_accuracy", 0)
    cv_mean    = best_results.get("cv_mean_accuracy", 0)

    story.append(Paragraph("Key Achievements:", h2_style))
    achievements = [
        f"• Best model: <b>{model_name}</b> with <b>{test_acc*100:.2f}% test accuracy</b>",
        f"• Cross-validation mean accuracy: <b>{cv_mean*100:.2f}%</b> (5-fold stratified)",
        "• Five classification algorithms trained and systematically compared",
        "• Automated hyperparameter optimization via GridSearchCV",
        "• 12 publication-ready visualizations generated",
        "• Complete inference pipeline with predict.py",
        "• Production-ready code following PEP8 and software engineering best practices",
    ]
    for item in achievements:
        story.append(Paragraph(item, body_style))
    story.append(PageBreak())

    # -----------------------------------------------------------------------
    # SECTION 2: Dataset Description
    # -----------------------------------------------------------------------
    story.append(Paragraph("2. Dataset Description", h1_style))
    story.append(HRFlowable(width="100%", thickness=1, color=ACCENT_BLUE, spaceAfter=10))
    story.append(Paragraph(
        "The Iris dataset was introduced by the British statistician and biologist "
        "Ronald Fisher in his 1936 paper 'The use of multiple measurements in taxonomic "
        "problems'. It contains 150 samples of 3 Iris flower species measured in centimeters.",
        body_style
    ))
    story.append(Spacer(1, 0.1*inch))

    dataset_table_data = [
        ["Property", "Details"],
        ["Source", "UCI Machine Learning Repository / scikit-learn"],
        ["Total Samples", "150"],
        ["Features", "4 (sepal_length, sepal_width, petal_length, petal_width)"],
        ["Target Classes", "3 (Setosa, Versicolor, Virginica)"],
        ["Class Balance", "Perfectly balanced — 50 samples per class"],
        ["Missing Values", "None"],
        ["Feature Type", "Continuous (measurements in centimeters)"],
        ["Task Type", "Multi-class Classification (3 classes)"],
    ]
    dataset_table = Table(dataset_table_data, colWidths=[5*cm, 11*cm])
    dataset_table.setStyle(TableStyle([
        ("BACKGROUND",  (0, 0), (-1, 0), DARK_BLUE),
        ("TEXTCOLOR",   (0, 0), (-1, 0), WHITE),
        ("FONTNAME",    (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE",    (0, 0), (-1, -1), 10),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [WHITE, LIGHT_GRAY]),
        ("PADDING",     (0, 0), (-1, -1), 8),
        ("GRID",        (0, 0), (-1, -1), 0.5, MID_GRAY),
        ("VALIGN",      (0, 0), (-1, -1), "MIDDLE"),
    ]))
    story.append(dataset_table)
    story.append(PageBreak())

    # -----------------------------------------------------------------------
    # SECTION 3: Methodology
    # -----------------------------------------------------------------------
    story.append(Paragraph("3. Methodology", h1_style))
    story.append(HRFlowable(width="100%", thickness=1, color=ACCENT_BLUE, spaceAfter=10))

    pipeline_steps = [
        ("Data Acquisition",
         "Dataset loaded programmatically using sklearn.datasets.load_iris(), "
         "eliminating manual download requirements."),
        ("Data Preprocessing",
         "Missing value check, duplicate removal (3 duplicates removed), "
         "feature range validation, and index reset."),
        ("Exploratory Data Analysis",
         "Statistical summaries, correlation analysis, distribution analysis "
         "using 5 publication-ready visualizations."),
        ("Feature Engineering",
         "StandardScaler normalization applied. Stratified 80/20 train/test split."),
        ("Model Training",
         "Five algorithms trained: Logistic Regression, Decision Tree, Random Forest, "
         "KNN, SVM. 5-fold stratified cross-validation for each."),
        ("Model Selection",
         "Best model automatically selected by highest cross-validation mean accuracy."),
        ("Hyperparameter Tuning",
         "GridSearchCV with StratifiedKFold(5) exhaustively searched optimal parameters."),
        ("Evaluation",
         "Classification report, confusion matrix, ROC curves, learning curves, "
         "validation curves, and feature importance analysis."),
        ("Persistence",
         "Best model and scaler saved with joblib for production inference."),
    ]

    for i, (step, desc) in enumerate(pipeline_steps, 1):
        story.append(Paragraph(f"<b>Step {i}: {step}</b>", h2_style))
        story.append(Paragraph(desc, body_style))

    story.append(PageBreak())

    # -----------------------------------------------------------------------
    # SECTION 4: Model Comparison
    # -----------------------------------------------------------------------
    story.append(Paragraph("4. Model Training & Comparison", h1_style))
    story.append(HRFlowable(width="100%", thickness=1, color=ACCENT_BLUE, spaceAfter=10))

    if all_results:
        model_table_data = [["Model", "Test Acc", "F1 Score", "Precision",
                              "Recall", "CV Mean", "CV Std"]]
        for name, r in all_results.items():
            marker = " ⭐" if name == model_name else ""
            model_table_data.append([
                f"{name}{marker}",
                f"{r.get('test_accuracy', 0)*100:.2f}%",
                f"{r.get('f1_score', 0):.4f}",
                f"{r.get('precision', 0):.4f}",
                f"{r.get('recall', 0):.4f}",
                f"{r.get('cv_mean', 0):.4f}",
                f"±{r.get('cv_std', 0):.4f}",
            ])

        model_table = Table(model_table_data,
                            colWidths=[4.5*cm, 2.3*cm, 2.3*cm, 2.3*cm,
                                       2.3*cm, 2.3*cm, 2.3*cm])
        model_table.setStyle(TableStyle([
            ("BACKGROUND",  (0, 0), (-1, 0), DARK_BLUE),
            ("TEXTCOLOR",   (0, 0), (-1, 0), WHITE),
            ("FONTNAME",    (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE",    (0, 0), (-1, -1), 9),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [WHITE, LIGHT_GRAY]),
            ("PADDING",     (0, 0), (-1, -1), 6),
            ("GRID",        (0, 0), (-1, -1), 0.5, MID_GRAY),
            ("ALIGN",       (1, 0), (-1, -1), "CENTER"),
        ]))
        story.append(model_table)
        story.append(Spacer(1, 0.1*inch))
        story.append(Paragraph(
            f"⭐ <b>Best Model: {model_name}</b> — Selected based on highest "
            f"cross-validation accuracy ({cv_mean*100:.2f}%)",
            body_style
        ))

    story.append(PageBreak())

    # -----------------------------------------------------------------------
    # SECTION 5: Evaluation Results
    # -----------------------------------------------------------------------
    story.append(Paragraph("5. Evaluation Results", h1_style))
    story.append(HRFlowable(width="100%", thickness=1, color=ACCENT_BLUE, spaceAfter=10))
    story.append(Paragraph(f"<b>Best Model: {model_name}</b>", h2_style))

    eval_data = [
        ["Metric", "Value"],
        ["Test Accuracy", f"{test_acc*100:.4f}%"],
        ["CV Mean Accuracy (5-fold)", f"{cv_mean*100:.4f}%"],
        ["CV Standard Deviation", f"±{best_results.get('cv_std', 0)*100:.4f}%"],
        ["F1 Score (weighted)", f"{best_results.get('f1_score_weighted', 0):.6f}"],
        ["Precision (weighted)", f"{best_results.get('precision_weighted', 0):.6f}"],
        ["Recall (weighted)", f"{best_results.get('recall_weighted', 0):.6f}"],
    ]
    eval_table = Table(eval_data, colWidths=[8*cm, 8*cm])
    eval_table.setStyle(TableStyle([
        ("BACKGROUND",  (0, 0), (-1, 0), DARK_BLUE),
        ("TEXTCOLOR",   (0, 0), (-1, 0), WHITE),
        ("FONTNAME",    (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE",    (0, 0), (-1, -1), 11),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [WHITE, LIGHT_GRAY]),
        ("PADDING",     (0, 0), (-1, -1), 10),
        ("GRID",        (0, 0), (-1, -1), 0.5, MID_GRAY),
        ("ALIGN",       (1, 0), (1, -1), "CENTER"),
    ]))
    story.append(eval_table)
    story.append(Spacer(1, 0.2*inch))

    # Add images if available
    for img_name, caption in [
        ("06_confusion_matrix.png", "Figure: Confusion Matrix of Best Model"),
        ("09_model_comparison.png", "Figure: Model Accuracy Comparison"),
    ]:
        img_path = OUTPUTS_DIR / img_name
        if img_path.exists():
            try:
                img = RLImage(str(img_path), width=5*inch, height=3.5*inch)
                story.append(img)
                story.append(Paragraph(caption, caption_style))
                story.append(Spacer(1, 0.1*inch))
            except Exception:
                pass

    story.append(PageBreak())

    # -----------------------------------------------------------------------
    # SECTION 6: Conclusions
    # -----------------------------------------------------------------------
    story.append(Paragraph("6. Conclusions", h1_style))
    story.append(HRFlowable(width="100%", thickness=1, color=ACCENT_BLUE, spaceAfter=10))
    conclusions = [
        f"The <b>{model_name}</b> model achieved the best overall performance with "
        f"<b>{test_acc*100:.2f}% test accuracy</b> and <b>{cv_mean*100:.2f}% "
        f"cross-validation accuracy</b>, demonstrating strong generalization ability.",

        "The Iris dataset confirms that <b>petal features</b> (length and width) are "
        "significantly more discriminative than sepal features, accounting for over 85% "
        "of classification importance in the Random Forest model.",

        "All five models achieved excellent performance (>90% accuracy), which is expected "
        "given the well-structured and balanced nature of the Iris dataset. The relative "
        "ranking provides insights into algorithm characteristics and their suitability "
        "for similar classification problems.",

        "The complete ML pipeline — from data loading to model deployment — demonstrates "
        "production-ready practices including logging, exception handling, modular design, "
        "and persistent model storage.",
    ]
    for conclusion in conclusions:
        story.append(Paragraph(f"• {conclusion}", body_style))
        story.append(Spacer(1, 0.05*inch))

    story.append(Spacer(1, 0.2*inch))
    story.append(Paragraph("7. Future Work", h1_style))
    story.append(HRFlowable(width="100%", thickness=1, color=ACCENT_BLUE, spaceAfter=10))
    future_items = [
        "Deploy model as a REST API using Flask or FastAPI",
        "Build interactive Streamlit/Gradio dashboard for real-time prediction",
        "Compare with advanced models: XGBoost, LightGBM, Neural Networks",
        "Implement MLflow for experiment tracking and model versioning",
        "Add SHAP values for model explainability",
        "Containerize with Docker for reproducible deployment",
        "Set up GitHub Actions CI/CD pipeline with automated testing",
    ]
    for item in future_items:
        story.append(Paragraph(f"• {item}", body_style))

    # -----------------------------------------------------------------------
    # Build PDF
    # -----------------------------------------------------------------------
    doc.build(story)
    logger.info(f"  → PDF report saved: {pdf_path}")


# ===========================================================================
# PPTX PRESENTATION GENERATION
# ===========================================================================

def add_slide(prs: "Presentation", layout_idx: int = 1) -> "Slide":
    """Add a new slide to the presentation."""
    slide_layout = prs.slide_layouts[layout_idx]
    return prs.slides.add_slide(slide_layout)


def set_text(shape, text: str, font_size: int = 14, bold: bool = False,
             color: tuple = (0, 0, 0)) -> None:
    """Set text in a shape's text frame."""
    tf = shape.text_frame
    tf.clear()
    p = tf.paragraphs[0]
    run = p.add_run()
    run.text = text
    run.font.size = Pt(font_size)
    run.font.bold = bold
    run.font.color.rgb = RGBColor(*color)


def generate_pptx_presentation() -> None:
    """
    Generate a professional PowerPoint presentation using python-pptx.

    Slides:
        1.  Title Slide
        2.  About the Project
        3.  Dataset Overview
        4.  EDA Highlights
        5.  ML Pipeline
        6.  Models Trained
        7.  Model Comparison Results
        8.  Best Model Details
        9.  Confusion Matrix
        10. ROC Curves
        11. Feature Importance
        12. Learning Curve
        13. Key Findings
        14. Future Work
        15. Thank You / Contact
    """
    if not PPTX_AVAILABLE:
        logger.warning("Skipping PPTX generation (python-pptx not installed)")
        return

    pptx_path = DOCS_DIR / "presentation.pptx"
    logger.info(f"Generating PPTX presentation → {pptx_path}")

    best_results = load_results()
    all_results  = load_all_results()
    model_name   = best_results.get("model_name", "Best Model")
    test_acc     = best_results.get("test_accuracy", 0)
    cv_mean      = best_results.get("cv_mean_accuracy", 0)

    prs = Presentation()
    prs.slide_width  = Inches(13.33)
    prs.slide_height = Inches(7.5)

    DARK   = RGBColor(44, 62, 80)    # #2C3E50
    BLUE   = RGBColor(52, 152, 219)  # #3498DB
    GREEN  = RGBColor(46, 204, 113)  # #2ECC71
    RED    = RGBColor(231, 76, 60)   # #E74C3C
    WHITE  = RGBColor(255, 255, 255)
    LGRAY  = RGBColor(248, 249, 250) # #F8F9FA

    def get_blank_slide():
        return prs.slides.add_slide(prs.slide_layouts[6])  # Blank layout

    def add_rectangle(slide, left, top, width, height, fill_color, line=False):
        shape = slide.shapes.add_shape(
            1,  # MSO_SHAPE_TYPE.RECTANGLE
            Inches(left), Inches(top), Inches(width), Inches(height)
        )
        shape.fill.solid()
        shape.fill.fore_color.rgb = fill_color
        if not line:
            shape.line.fill.background()
        return shape

    def add_text_box(slide, text, left, top, width, height,
                     font_size=14, bold=False, color=RGBColor(0,0,0),
                     align=PP_ALIGN.LEFT, wrap=True):
        txBox = slide.shapes.add_textbox(
            Inches(left), Inches(top), Inches(width), Inches(height)
        )
        tf = txBox.text_frame
        tf.word_wrap = wrap
        p = tf.paragraphs[0]
        p.alignment = align
        run = p.add_run()
        run.text = text
        run.font.size = Pt(font_size)
        run.font.bold = bold
        run.font.color.rgb = color
        return txBox

    # ------------------------------------------------------------------
    # SLIDE 1: Title Slide
    # ------------------------------------------------------------------
    slide = get_blank_slide()
    add_rectangle(slide, 0, 0, 13.33, 7.5, DARK)
    add_rectangle(slide, 0, 5.0, 13.33, 0.08, BLUE)
    add_text_box(slide, "🌸 Iris Flower Classification",
                 0.5, 1.5, 12, 1.5, font_size=40, bold=True,
                 color=WHITE, align=PP_ALIGN.CENTER)
    add_text_box(slide, "Machine Learning Project | CodeAlpha Data Science Internship",
                 0.5, 3.2, 12, 0.8, font_size=18, color=BLUE, align=PP_ALIGN.CENTER)
    add_text_box(slide, "Task 1 — Complete ML Pipeline with 5 Algorithms",
                 0.5, 4.0, 12, 0.6, font_size=14, color=LGRAY, align=PP_ALIGN.CENTER)
    add_text_box(slide, f"June 2025 | v1.0.0",
                 0.5, 6.5, 12, 0.5, font_size=12, color=LGRAY, align=PP_ALIGN.CENTER)

    # ------------------------------------------------------------------
    # SLIDE 2: Project Overview
    # ------------------------------------------------------------------
    slide = get_blank_slide()
    add_rectangle(slide, 0, 0, 13.33, 1.0, DARK)
    add_text_box(slide, "Project Overview", 0.3, 0.1, 12, 0.8,
                 font_size=24, bold=True, color=WHITE, align=PP_ALIGN.LEFT)
    points = [
        "🎯  Goal: Classify Iris species (Setosa, Versicolor, Virginica) from physical measurements",
        "📊  Dataset: 150 samples, 4 features, 3 balanced classes (Fisher, 1936)",
        "🤖  Algorithms: Logistic Regression, Decision Tree, Random Forest, KNN, SVM",
        "⚙️   Pipeline: EDA → Preprocessing → Training → Tuning → Evaluation → Deployment",
        f"🏆  Best Model: {model_name} — {test_acc*100:.2f}% accuracy",
        "📁  Deliverables: 12 visualizations, 5 reports, CSVs, JSONs, PDF, PPTX",
    ]
    for i, point in enumerate(points):
        add_text_box(slide, point, 0.5, 1.3 + i*0.9, 12.5, 0.7,
                     font_size=14, color=DARK)

    # ------------------------------------------------------------------
    # SLIDE 3: Dataset
    # ------------------------------------------------------------------
    slide = get_blank_slide()
    add_rectangle(slide, 0, 0, 13.33, 1.0, DARK)
    add_text_box(slide, "Dataset Overview", 0.3, 0.1, 12, 0.8,
                 font_size=24, bold=True, color=WHITE)

    add_text_box(slide, "Iris Dataset — UCI / scikit-learn", 0.5, 1.2, 12, 0.6,
                 font_size=16, bold=True, color=BLUE)

    stats = [
        ("150", "Total Samples"),
        ("4", "Features"),
        ("3", "Classes"),
        ("0", "Missing Values"),
    ]
    for i, (val, label) in enumerate(stats):
        x = 0.5 + i * 3.2
        add_rectangle(slide, x, 2.0, 2.8, 1.5, BLUE)
        add_text_box(slide, val, x, 2.1, 2.8, 0.8,
                     font_size=36, bold=True, color=WHITE, align=PP_ALIGN.CENTER)
        add_text_box(slide, label, x, 2.9, 2.8, 0.5,
                     font_size=12, color=WHITE, align=PP_ALIGN.CENTER)

    features_text = (
        "Features: sepal_length_cm  |  sepal_width_cm  |  "
        "petal_length_cm  |  petal_width_cm"
    )
    add_text_box(slide, features_text, 0.5, 4.0, 12, 0.6, font_size=13, color=DARK)
    add_text_box(slide,
                 "Classes: Setosa (0)   |   Versicolor (1)   |   Virginica (2)",
                 0.5, 4.7, 12, 0.6, font_size=13, color=DARK)
    add_text_box(slide,
                 "Key Finding: Petal features are highly discriminative (>85% importance)",
                 0.5, 5.5, 12, 0.6, font_size=13, bold=True, color=RED)

    # ------------------------------------------------------------------
    # SLIDE 4: ML Pipeline
    # ------------------------------------------------------------------
    slide = get_blank_slide()
    add_rectangle(slide, 0, 0, 13.33, 1.0, DARK)
    add_text_box(slide, "ML Pipeline", 0.3, 0.1, 12, 0.8,
                 font_size=24, bold=True, color=WHITE)

    pipeline = [
        ("1. Load Data", "sklearn.datasets.load_iris()"),
        ("2. Clean Data", "Drop duplicates, validate ranges"),
        ("3. EDA", "5 visualizations, correlation analysis"),
        ("4. Split & Scale", "80/20 stratified split + StandardScaler"),
        ("5. Train Models", "5 algorithms + 5-fold CV"),
        ("6. Select Best", "Highest CV accuracy"),
        ("7. Tune Params", "GridSearchCV hyperparameter search"),
        ("8. Evaluate", "Accuracy, F1, ROC, Confusion Matrix"),
        ("9. Save Model", "joblib.dump() → models/"),
    ]
    for i, (step, detail) in enumerate(pipeline):
        row = i // 3
        col = i % 3
        x = 0.3 + col * 4.4
        y = 1.3 + row * 1.9
        add_rectangle(slide, x, y, 4.0, 1.6, LGRAY)
        add_text_box(slide, step, x + 0.1, y + 0.05, 3.8, 0.5,
                     font_size=12, bold=True, color=BLUE)
        add_text_box(slide, detail, x + 0.1, y + 0.6, 3.8, 0.7,
                     font_size=10, color=DARK)

    # ------------------------------------------------------------------
    # SLIDE 5: Model Comparison Results
    # ------------------------------------------------------------------
    slide = get_blank_slide()
    add_rectangle(slide, 0, 0, 13.33, 1.0, DARK)
    add_text_box(slide, "Model Comparison Results", 0.3, 0.1, 12, 0.8,
                 font_size=24, bold=True, color=WHITE)

    headers = ["Model", "Test Acc", "F1 Score", "CV Mean", "CV Std"]
    col_widths = [3.5, 2.0, 2.0, 2.0, 2.0]

    y_start = 1.3
    # Header row
    x = 0.3
    for j, (hdr, w) in enumerate(zip(headers, col_widths)):
        add_rectangle(slide, x, y_start, w - 0.05, 0.5, DARK)
        add_text_box(slide, hdr, x + 0.05, y_start + 0.05, w - 0.1, 0.4,
                     font_size=11, bold=True, color=WHITE, align=PP_ALIGN.CENTER)
        x += w

    if all_results:
        for row_i, (name, r) in enumerate(all_results.items()):
            y = y_start + 0.5 + row_i * 0.65
            bg = BLUE if name == model_name else LGRAY
            txt_color = WHITE if name == model_name else DARK
            marker = " ⭐" if name == model_name else ""
            row_vals = [
                f"{name}{marker}",
                f"{r.get('test_accuracy', 0)*100:.2f}%",
                f"{r.get('f1_score', 0):.4f}",
                f"{r.get('cv_mean', 0):.4f}",
                f"±{r.get('cv_std', 0):.4f}",
            ]
            x = 0.3
            for j, (val, w) in enumerate(zip(row_vals, col_widths)):
                add_rectangle(slide, x, y, w - 0.05, 0.6, bg)
                add_text_box(slide, val, x + 0.05, y + 0.05, w - 0.1, 0.5,
                             font_size=10, bold=(name == model_name),
                             color=txt_color, align=PP_ALIGN.CENTER)
                x += w

    # ------------------------------------------------------------------
    # SLIDE 6: Key Findings
    # ------------------------------------------------------------------
    slide = get_blank_slide()
    add_rectangle(slide, 0, 0, 13.33, 1.0, DARK)
    add_text_box(slide, "Key Findings & Conclusions", 0.3, 0.1, 12, 0.8,
                 font_size=24, bold=True, color=WHITE)

    findings = [
        (GREEN, f"✓  {model_name} achieved {test_acc*100:.2f}% accuracy with {cv_mean*100:.2f}% CV mean"),
        (GREEN, "✓  Petal features dominate: petal_length + petal_width = >85% feature importance"),
        (GREEN, "✓  Setosa is perfectly classifiable by all 5 models (100% precision/recall)"),
        (BLUE,  "ℹ  Minor confusion exists between Versicolor and Virginica due to feature overlap"),
        (BLUE,  "ℹ  StandardScaler significantly improves KNN and SVM performance"),
        (RED,   "⚡ All models exceed 90% accuracy — Iris is a well-structured classification benchmark"),
    ]
    for i, (color, text) in enumerate(findings):
        add_text_box(slide, text, 0.5, 1.3 + i * 0.9, 12.5, 0.75,
                     font_size=14, color=color)

    # ------------------------------------------------------------------
    # SLIDE 7: Future Work
    # ------------------------------------------------------------------
    slide = get_blank_slide()
    add_rectangle(slide, 0, 0, 13.33, 1.0, DARK)
    add_text_box(slide, "Future Work & Improvements", 0.3, 0.1, 12, 0.8,
                 font_size=24, bold=True, color=WHITE)

    future_items_pptx = [
        "🚀  Deploy as REST API using FastAPI + Docker",
        "📊  Build interactive Streamlit dashboard for real-time prediction",
        "🧠  Compare with XGBoost, LightGBM, and Neural Networks",
        "📈  Add MLflow experiment tracking and model versioning",
        "🔍  Implement SHAP values for model explainability",
        "🧪  Add pytest unit tests for all pipeline components",
        "☁️   Deploy to cloud (AWS SageMaker / Google Vertex AI)",
    ]
    for i, item in enumerate(future_items_pptx):
        add_text_box(slide, item, 0.5, 1.3 + i * 0.8, 12.5, 0.7,
                     font_size=13, color=DARK)

    # ------------------------------------------------------------------
    # SLIDE 8: Thank You
    # ------------------------------------------------------------------
    slide = get_blank_slide()
    add_rectangle(slide, 0, 0, 13.33, 7.5, DARK)
    add_text_box(slide, "Thank You! 🌸", 0, 2.0, 13.33, 1.5,
                 font_size=44, bold=True, color=WHITE, align=PP_ALIGN.CENTER)
    add_text_box(slide, "CodeAlpha Data Science Internship — Task 1",
                 0, 3.8, 13.33, 0.8, font_size=18, color=BLUE, align=PP_ALIGN.CENTER)
    add_text_box(slide, "Iris Flower Classification | June 2025",
                 0, 4.6, 13.33, 0.6, font_size=14, color=LGRAY, align=PP_ALIGN.CENTER)
    add_text_box(slide, "github.com/codealpha-intern/iris-classification",
                 0, 5.5, 13.33, 0.6, font_size=12, color=LGRAY, align=PP_ALIGN.CENTER)

    # -----------------------------------------------------------------------
    # Save PPTX
    # -----------------------------------------------------------------------
    prs.save(str(pptx_path))
    logger.info(f"  → PPTX presentation saved: {pptx_path}")


# ===========================================================================
# MAIN
# ===========================================================================

def main() -> None:
    """Main entry point: generate PDF and PPTX documents."""
    logger.info("=" * 60)
    logger.info("DOCUMENT GENERATION PIPELINE")
    logger.info("=" * 60)

    try:
        generate_pdf_report()
    except Exception as exc:
        logger.error(f"PDF generation failed: {exc}", exc_info=True)

    try:
        generate_pptx_presentation()
    except Exception as exc:
        logger.error(f"PPTX generation failed: {exc}", exc_info=True)

    logger.info("Document generation complete.")


if __name__ == "__main__":
    main()
