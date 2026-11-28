"""
Generate docs/Water_Potability_Research_Report.pdf using ReportLab.

All model metrics are loaded directly from backend/models/model_results.json.
External reference values (base-paper figures, old-vs-new comparison, missingness
rates, and Raspberry Pi 4B benchmark measurements) are stored in REFERENCE_VALUES.
"""

import json
import os
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

# Clearly-commented external reference values (verified in session)
REFERENCE_VALUES = {
    "old_vs_new": {
        "old_accuracy": 0.6509,
        "old_roc_auc": 0.6576,
        "new_accuracy": 0.6601,
        "new_roc_auc": 0.6631,
        "disagree_rows": 48,
        "new_right_old_wrong": 27,
        "old_right_new_wrong": 21,
        "mcnemar_exact_p": 0.471,
        "acc_diff_bootstrap_ci95_pct": "[-1.07, +3.05] percentage points",
        "auc_diff_bootstrap_ci95": "[-0.010, +0.021]",
        "old_30split": "acc 0.659 +/- 0.017, bal-acc 0.628 +/- 0.018, AUC 0.687 +/- 0.019",
    },
    "missingness": {
        "ph_missing_potable_rate": 0.360,
        "ph_present_potable_rate": 0.395,
        "sulfate_missing_potable_rate": 0.375,
        "sulfate_present_potable_rate": 0.395,
        "thm_missing_potable_rate": 0.340,
        "thm_present_potable_rate": 0.393,
    },
    "base_paper": {
        "citation": "Relangi et al., Scientific Reports 16, 25661 (2026), DOI: 10.1038/s41598-026-54560-7",
        "reported_rf_smote_acc": "71.83%",
        "fig10_smote_mahakil_n": 799,
        "fig10_smote_breakdown": "423 non-potable and 376 potable",
        "fig10a_unmodified_n": 655,
        "fig10a_unmodified_rf": "(349 + 86) / 655 = 66.4%",
    },
    "raspberry_pi_4b": {
        "hardware": "Raspberry Pi 4B (8 GB, 64-bit Pi OS, Python 3.13)",
        "server": "gunicorn 2 workers x 4 threads, 200 sequential localhost POSTs",
        "median_latency_ms": 171.4,
        "p95_latency_ms": 187.0,
        "throughput_rps": 6.4,
        "resident_memory_mib": "~425 MiB (upper bound)",
        "cpu_temp_c": "39.9 -> 43.8 C",
    },
}


def styled_table(data, col_widths=None, header_bg="#0f2942"):
    tbl = Table(data, colWidths=col_widths, repeatRows=1)
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(header_bg)),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    return tbl


def build_pdf():
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.dirname(here)
    results_path = os.path.join(root, "backend", "models", "model_results.json")
    out_pdf = os.path.join(here, "Water_Potability_Research_Report.pdf")

    with open(results_path, "r", encoding="utf-8") as f:
        res = json.load(f)

    tm = res["test_metrics"]
    conf_mat = tm["confusion_matrix"]
    mb = res["majority_baseline"]
    rob = res["robustness_30split"]

    doc = SimpleDocTemplate(
        out_pdf,
        pagesize=A4,
        leftMargin=1.8 * cm,
        rightMargin=1.8 * cm,
        topMargin=1.8 * cm,
        bottomMargin=1.8 * cm,
        title="AquaPredict Water Potability Research Report",
        author="Yash Singhla",
    )

    styles = getSampleStyleSheet()
    title_st = ParagraphStyle("TitleCustom", parent=styles["Title"], fontSize=18, textColor=colors.HexColor("#0f2942"), spaceAfter=6)
    sub_st = ParagraphStyle("SubCustom", parent=styles["Normal"], fontSize=10, textColor=colors.HexColor("#475569"), spaceAfter=14)
    h2_st = ParagraphStyle("H2Custom", parent=styles["Heading2"], fontSize=12.5, textColor=colors.HexColor("#0f2942"), spaceBefore=12, spaceAfter=6)
    body_st = ParagraphStyle("BodyCustom", parent=styles["Normal"], fontSize=9.5, leading=13.5, spaceAfter=6)
    note_st = ParagraphStyle(
        "NoteCustom",
        parent=styles["Normal"],
        fontSize=9,
        leading=12.5,
        backColor=colors.HexColor("#fffbeb"),
        borderColor=colors.HexColor("#f59e0b"),
        borderWidth=0.8,
        borderPadding=8,
        spaceAfter=10,
    )

    story = []

    # Section 1: Title & Executive Summary
    story.append(Paragraph("AquaPredict: Water Potability Research &amp; Evaluation Report", title_st))
    story.append(Paragraph(f"Author: Yash Singhla | scikit-learn {res['sklearn_version']} | Seed {res['seed']}", sub_st))
    story.append(
        Paragraph(
            "<b>Limitation Notice:</b> Research prototype trained on a public dataset; ~66% accuracy; "
            "not a water-safety certification. Accredited chemical and microbiological laboratory testing "
            "is required before making drinking-water decisions.",
            note_st,
        )
    )
    story.append(Paragraph("1. Executive Summary", h2_st))
    story.append(
        Paragraph(
            f"This report documents the leak-free evaluation of the AquaPredict water potability pipeline on the "
            f"public Kaggle Water Potability dataset ({res['n_total']:,} rows; {res['n_train']:,} train / {res['n_test']} test). "
            f"The active model is a scikit-learn Pipeline combining median imputation with a 300-tree Random Forest "
            f"(max_depth=20, min_samples_leaf=1). On the held-out test split, it achieves accuracy {tm['accuracy']:.4f}, "
            f"balanced accuracy {tm['balanced_accuracy']:.4f}, macro-F1 {tm['macro_f1']:.4f}, and ROC-AUC {tm['roc_auc']:.4f}, "
            f"compared with the majority-class baseline of {mb['accuracy']:.4f} accuracy and {mb['macro_f1']:.4f} macro-F1.",
            body_st,
        )
    )

    # Section 2: Dataset & Evaluation Protocol
    story.append(Paragraph("2. Dataset &amp; Evaluation Protocol", h2_st))
    story.append(
        Paragraph(
            f"The dataset contains {res['n_total']:,} water samples ({res['class_balance_total']['non_potable']:,} non-potable, "
            f"{res['class_balance_total']['potable']:,} potable) across 9 physicochemical features: "
            f"{', '.join(res['features'])}. Missingness checks indicate missingness is not strongly informative: "
            f"potable rate is {REFERENCE_VALUES['missingness']['ph_missing_potable_rate']:.3f} when pH is missing vs. "
            f"{REFERENCE_VALUES['missingness']['ph_present_potable_rate']:.3f} when present; "
            f"{REFERENCE_VALUES['missingness']['sulfate_missing_potable_rate']:.3f} vs. "
            f"{REFERENCE_VALUES['missingness']['sulfate_present_potable_rate']:.3f} for Sulfate; and "
            f"{REFERENCE_VALUES['missingness']['thm_missing_potable_rate']:.3f} vs. "
            f"{REFERENCE_VALUES['missingness']['thm_present_potable_rate']:.3f} for Trihalomethanes.",
            body_st,
        )
    )
    story.append(
        Paragraph(
            f"<b>Protocol:</b> {res['protocol']} All preprocessing (median imputation, plus StandardScaler for SVM/linear CV baselines) "
            f"is fitted strictly inside training data.",
            body_st,
        )
    )

    # Section 3: Model Architecture & Held-Out Test Results
    story.append(Paragraph("3. Model Architecture &amp; Held-Out Test Results (n = 656)", h2_st))
    test_rows = [
        ["Metric", "Random Forest Pipeline", "Majority Baseline"],
        ["Accuracy", f"{tm['accuracy']:.4f}", f"{mb['accuracy']:.4f}"],
        ["Balanced Accuracy", f"{tm['balanced_accuracy']:.4f}", f"{mb['balanced_accuracy']:.4f}"],
        ["Precision (Potable)", f"{tm['precision_potable']:.4f}", "0.0000"],
        ["Recall (Potable)", f"{tm['recall_potable']:.4f}", "0.0000"],
        ["F1 (Potable)", f"{tm['f1_potable']:.4f}", "0.0000"],
        ["Macro-F1", f"{tm['macro_f1']:.4f}", f"{mb['macro_f1']:.4f}"],
        ["ROC-AUC", f"{tm['roc_auc']:.4f}", "0.5000"],
        ["PR-AUC (Potable / Non-Potable)", f"{tm['pr_auc_potable']:.4f} / {tm['pr_auc_non_potable']:.4f}", "—"],
    ]
    story.append(styled_table(test_rows, col_widths=[6.5 * cm, 5.5 * cm, 5.0 * cm]))
    story.append(Spacer(1, 8))

    cm_rows = [
        ["Confusion Matrix (n = 656)", "Predicted Non-Potable (0)", "Predicted Potable (1)"],
        ["Actual Non-Potable (0)", f"{conf_mat['tn']} (TN)", f"{conf_mat['fp']} (FP)"],
        ["Actual Potable (1)", f"{conf_mat['fn']} (FN)", f"{conf_mat['tp']} (TP)"],
    ]
    story.append(styled_table(cm_rows, col_widths=[6.0 * cm, 5.5 * cm, 5.5 * cm]))
    story.append(Spacer(1, 6))
    story.append(
        Paragraph(
            f"<b>Safety-relevant error profile:</b> Potable recall is {tm['recall_potable']*100:.1f}% "
            f"({conf_mat['tp']} of {conf_mat['tp']+conf_mat['fn']} potable samples detected), and {conf_mat['fp']} of {conf_mat['tn']+conf_mat['fp']} "
            f"non-potable samples ({conf_mat['fp']/(conf_mat['tn']+conf_mat['fp'])*100:.1f}%) are wrongly predicted as potable.",
            body_st,
        )
    )

    # Section 4: Cross-Validation, 30-Split Robustness & Old-vs-New Comparison
    story.append(Paragraph("4. Cross-Validation, 30-Split Robustness &amp; Old-vs-New Comparison", h2_st))
    cv_rows = [["Model (5-Fold Stratified Train CV)", "Accuracy", "Balanced Acc", "Macro-F1"]]
    for row in res["cv_5fold_train"]:
        cv_rows.append(
            [
                row["model"],
                f"{row['accuracy_mean']:.3f} +/- {row['accuracy_std']:.3f}",
                f"{row['balanced_accuracy_mean']:.3f} +/- {row['balanced_accuracy_std']:.3f}",
                f"{row['macro_f1_mean']:.3f} +/- {row['macro_f1_std']:.3f}",
            ]
        )
    story.append(styled_table(cv_rows, col_widths=[6.8 * cm, 3.4 * cm, 3.4 * cm, 3.4 * cm]))
    story.append(Spacer(1, 6))
    story.append(
        Paragraph(
            f"<b>30-Split Robustness (StratifiedShuffleSplit, test_size=0.2, random_state=1):</b> "
            f"accuracy {rob['accuracy_mean']:.3f} +/- {rob['accuracy_std']:.3f}, "
            f"balanced accuracy {rob['balanced_accuracy_mean']:.3f} +/- {rob['balanced_accuracy_std']:.3f}, "
            f"ROC-AUC {rob['roc_auc_mean']:.3f} +/- {rob['roc_auc_std']:.3f}.",
            body_st,
        )
    )
    ov = REFERENCE_VALUES["old_vs_new"]
    story.append(
        Paragraph(
            f"<b>Old vs. New Model on the Same {res['n_test']} Test Rows:</b> The previous balanced-weight Random Forest "
            f"(mean imputation + MinMax scaling) scored {ov['old_accuracy']:.4f} accuracy and {ov['old_roc_auc']:.4f} ROC-AUC "
            f"vs. {ov['new_accuracy']:.4f} and {ov['new_roc_auc']:.4f} for the new pipeline. They disagree on {ov['disagree_rows']} rows "
            f"(new right / old wrong = {ov['new_right_old_wrong']}, old right / new wrong = {ov['old_right_new_wrong']}; "
            f"McNemar exact p = {ov['mcnemar_exact_p']}). Paired bootstrap 95% CI of accuracy difference is "
            f"{ov['acc_diff_bootstrap_ci95_pct']} and AUC difference is {ov['auc_diff_bootstrap_ci95']}; "
            f"there is no statistically significant difference.",
            body_st,
        )
    )

    # Section 5: Feature Signal & Limitations
    story.append(Paragraph("5. Feature Signal &amp; Key Limitations", h2_st))
    feat_rows = [["Feature", "Perm. Importance (Macro-F1 Drop)", "Impurity Importance"]]
    imp_map = res["impurity_feature_importance"]
    for item in res["permutation_importance_macro_f1"]:
        f_name = item["feature"]
        feat_rows.append(
            [
                f_name,
                f"{item['importance_mean']:+.4f} +/- {item['importance_std']:.4f}",
                f"{imp_map.get(f_name, 0.0):.4f}",
            ]
        )
    story.append(styled_table(feat_rows, col_widths=[5.5 * cm, 6.0 * cm, 5.5 * cm]))
    story.append(Spacer(1, 6))
    story.append(
        Paragraph(
            "<b>Limitations:</b> Across tree and kernel classifiers, ~66-67% is the realistic accuracy ceiling for this dataset. "
            "Permutation importance shows modest signal in Sulfate and ph, while several features contribute near-zero or negative "
            "(noise) importance. Moreover, the Kaggle dataset's labeling procedure is undocumented and excludes microbiological tests.",
            body_st,
        )
    )

    # Section 6: Literature Comparison
    story.append(Paragraph("6. Literature Comparison (Cautious Review)", h2_st))
    bp = REFERENCE_VALUES["base_paper"]
    story.append(
        Paragraph(
            f"The cited base paper ({bp['citation']}) reports {bp['reported_rf_smote_acc']} accuracy for Random Forest on this "
            f"dataset after SMOTE. In its Figure 10, the SMOTE and MAHAKIL test confusion matrices each total {bp['fig10_smote_mahakil_n']} "
            f"samples (SMOTE: {bp['fig10_smote_breakdown']}), where 799 is 20% of 2 x 1,998 = 3,996; the unmodified-data matrix (Fig. 10a) "
            f"totals {bp['fig10a_unmodified_n']} samples and Random Forest achieves {bp['fig10a_unmodified_rf']}. Although the paper's text "
            f"states oversampling was applied to the training set only, these Figure 10 counts are consistent with oversampling before the "
            f"split, which would inflate the reported {bp['reported_rf_smote_acc']}; the authors should clarify.",
            body_st,
        )
    )
    story.append(
        Paragraph(
            "Other minor inconsistencies noted in the paper include sample count 718 vs. 781 for Drinking Water Final, "
            "GAN noise dimension 16 (text) vs. 64 (Table 7), the Figure 10d label, the typo 'SOMTE', and Eq. 4 missing "
            "the leading minus sign. As an unverified hypothesis (we did not have that dataset), the Drinking Water Final "
            "dataset includes a WQI column, and if potability were derived from WQI that would explain near-perfect accuracy; "
            "we present this only as a question for the authors.",
            body_st,
        )
    )

    # Section 7: System Architecture & Deployment
    story.append(Paragraph("7. System Architecture &amp; Deployment", h2_st))
    pi = REFERENCE_VALUES["raspberry_pi_4b"]
    story.append(
        Paragraph(
            f"The web application serves a Flask + Gunicorn REST API alongside a vanilla-JS frontend and deterministic WHO/BIS "
            f"threshold overrides. Secondary experimental modules (Kenya field sensor and CCME multiclass artifacts) are disabled "
            f"by default behind ENABLE_EXPERIMENTAL=1 because their labels are rule-derived and unverified. "
            f"<b>Raspberry Pi 4B Benchmark ({pi['hardware']}):</b> Under {pi['server']}, median latency was "
            f"{pi['median_latency_ms']} ms, p95 latency {pi['p95_latency_ms']} ms, throughput {pi['throughput_rps']} req/s, "
            f"resident memory {pi['resident_memory_mib']}, and CPU temperature {pi['cpu_temp_c']}.",
            body_st,
        )
    )

    doc.build(story)
    print(f"Generated {out_pdf}")


if __name__ == "__main__":
    build_pdf()
