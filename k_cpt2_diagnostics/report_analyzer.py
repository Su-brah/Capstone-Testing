import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from fpdf import FPDF


COHORT_CONFIGS = {
    "age_5_6": {
        "label": "5-6 years",
        "omission_threshold_pct": 35.0,
        "commission_threshold_pct": 25.0,
        "hrt_sd_threshold_ms": 150.0,
        # Younger cohort allowance: about 30-40% higher baseline motion than older children.
        "motion_allowance_multiplier": 1.35,
    }
}


def _safe_pct(numerator: int, denominator: int) -> float:
    return (numerator / denominator * 100.0) if denominator > 0 else 0.0


def analyze(game_csv: Path, vision_csv: Path, config: dict) -> dict:
    game_df = pd.read_csv(game_csv)
    vision_df = pd.read_csv(vision_csv)

    targets_shown = int((game_df["Event_Type"] == "TARGET_SHOWN").sum())
    nogos_shown = int((game_df["Event_Type"] == "NOGO_SHOWN").sum())
    misses = int((game_df["Event_Type"] == "MISS").sum())
    commissions = int((game_df["Event_Type"] == "COMMISSION_ERROR").sum())

    omission_rate = _safe_pct(misses, targets_shown)
    commission_rate = _safe_pct(commissions, nogos_shown)

    hit_rts = game_df.loc[game_df["Event_Type"] == "HIT", "Reaction_Time_ms"].dropna().astype(float)
    hrt_sd = float(np.std(hit_rts, ddof=1)) if len(hit_rts) > 1 else 0.0

    vision_df["Timestamp_ns"] = vision_df["Timestamp_ns"].astype("int64")
    vision_df["Motion_Score"] = vision_df["Motion_Score"].fillna(0).astype(float)
    t0 = int(vision_df["Timestamp_ns"].min())
    calibration_end = t0 + int(10 * 1e9)

    baseline = vision_df[vision_df["Timestamp_ns"] <= calibration_end]["Motion_Score"]
    baseline_mean = float(baseline.mean()) if len(baseline) else 0.0
    baseline_std = float(baseline.std(ddof=1)) if len(baseline) > 1 else 0.0
    session_mean = float(vision_df["Motion_Score"].mean()) if len(vision_df) else 0.0

    base_motion_threshold = baseline_mean + (2 * baseline_std)
    significant_motion_threshold = base_motion_threshold * config["motion_allowance_multiplier"]
    hyperactivity_flag = session_mean > significant_motion_threshold if len(baseline) > 1 else False

    return {
        "cohort_label": config["label"],
        "threshold_omission_pct": config["omission_threshold_pct"],
        "threshold_commission_pct": config["commission_threshold_pct"],
        "threshold_hrt_sd_ms": config["hrt_sd_threshold_ms"],
        "motion_allowance_multiplier": config["motion_allowance_multiplier"],
        "targets_shown": targets_shown,
        "nogos_shown": nogos_shown,
        "misses": misses,
        "commissions": commissions,
        "omission_rate_pct": omission_rate,
        "commission_rate_pct": commission_rate,
        "hrt_sd_ms": hrt_sd,
        "baseline_motion_mean": baseline_mean,
        "baseline_motion_std": baseline_std,
        "session_motion_mean": session_mean,
        "base_motion_threshold": base_motion_threshold,
        "motion_threshold": significant_motion_threshold,
        "flag_omission_inattention": omission_rate > config["omission_threshold_pct"],
        "flag_commission_impulsivity": commission_rate > config["commission_threshold_pct"],
        "flag_hrt_inconsistency": hrt_sd > config["hrt_sd_threshold_ms"],
        "flag_motion_hyperactivity": hyperactivity_flag,
    }


def print_report(result: dict) -> None:
    print("\n=== K-CPT2 Diagnostic Summary ===")
    print(f"Cohort profile: {result['cohort_label']}")
    print(f"Targets shown: {result['targets_shown']}")
    print(f"No-Go shown: {result['nogos_shown']}")
    print(f"Misses (omissions): {result['misses']} ({result['omission_rate_pct']:.2f}%)")
    print(f"Commissions (No-Go clicks): {result['commissions']} ({result['commission_rate_pct']:.2f}%)")
    print(f"HRT SD (ms): {result['hrt_sd_ms']:.2f}")
    print(f"Baseline motion mean/std: {result['baseline_motion_mean']:.2f}/{result['baseline_motion_std']:.2f}")
    print(
        f"Session motion mean: {result['session_motion_mean']:.2f} "
        f"(threshold: {result['motion_threshold']:.2f}, "
        f"allowance x{result['motion_allowance_multiplier']:.2f})"
    )

    print("\nFlags (Clinical SD thresholds):")
    print(
        f"- Inattention (Omissions > {result['threshold_omission_pct']:.0f}%): "
        f"{result['flag_omission_inattention']}"
    )
    print(
        f"- Impulsivity (Commissions > {result['threshold_commission_pct']:.0f}%): "
        f"{result['flag_commission_impulsivity']}"
    )
    print(
        f"- Consistency (HRT SD > {result['threshold_hrt_sd_ms']:.0f}ms): "
        f"{result['flag_hrt_inconsistency']}"
    )
    print(f"- Hyperactivity (Motion significant vs baseline): {result['flag_motion_hyperactivity']}")


def write_pdf_report(result: dict, pdf_path: Path) -> None:
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    pdf.set_font("Arial", "B", 16)
    pdf.cell(0, 10, "K-CPT2 Diagnostic Summary", ln=True)
    pdf.ln(2)

    pdf.set_font("Arial", "", 12)
    rows = [
        f"Cohort profile: {result['cohort_label']}",
        f"Targets shown: {result['targets_shown']}",
        f"No-Go shown: {result['nogos_shown']}",
        f"Misses (omissions): {result['misses']} ({result['omission_rate_pct']:.2f}%)",
        f"Commissions (No-Go clicks): {result['commissions']} ({result['commission_rate_pct']:.2f}%)",
        f"HRT SD (ms): {result['hrt_sd_ms']:.2f}",
        (
            "Baseline motion mean/std: "
            f"{result['baseline_motion_mean']:.2f}/{result['baseline_motion_std']:.2f}"
        ),
        (
            "Session motion mean: "
            f"{result['session_motion_mean']:.2f} "
            f"(threshold: {result['motion_threshold']:.2f}, "
            f"allowance x{result['motion_allowance_multiplier']:.2f})"
        ),
    ]
    for row in rows:
        pdf.multi_cell(0, 8, row)
        pdf.ln(0.5)

    pdf.ln(4)
    pdf.set_font("Arial", "B", 13)
    pdf.cell(0, 10, "Clinical Threshold Flags", ln=True)
    pdf.set_font("Arial", "", 12)
    flags = [
        (
            f"Inattention (Omissions > {result['threshold_omission_pct']:.0f}%): "
            f"{result['flag_omission_inattention']}"
        ),
        (
            f"Impulsivity (Commissions > {result['threshold_commission_pct']:.0f}%): "
            f"{result['flag_commission_impulsivity']}"
        ),
        (
            f"Consistency (HRT SD > {result['threshold_hrt_sd_ms']:.0f}ms): "
            f"{result['flag_hrt_inconsistency']}"
        ),
        f"Hyperactivity (Motion significant vs baseline): {result['flag_motion_hyperactivity']}",
    ]
    for flag in flags:
        pdf.multi_cell(0, 8, f"- {flag}")
        pdf.ln(0.5)

    pdf.output(str(pdf_path))


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze K-CPT2 game and vision logs.")
    parser.add_argument("--game-log", type=str, default="game_log.csv", help="Path to game_log.csv")
    parser.add_argument("--vision-log", type=str, default="vision_log.csv", help="Path to vision_log.csv")
    parser.add_argument("--pdf-out", type=str, default="diagnostic_report.pdf", help="Output PDF file path")
    parser.add_argument(
        "--cohort",
        type=str,
        default="age_5_6",
        choices=COHORT_CONFIGS.keys(),
        help="Evaluation cohort profile.",
    )
    args = parser.parse_args()

    result = analyze(Path(args.game_log), Path(args.vision_log), COHORT_CONFIGS[args.cohort])
    print_report(result)
    pdf_path = Path(args.pdf_out)
    write_pdf_report(result, pdf_path)
    print(f"\nPDF report written to: {pdf_path.resolve()}")


if __name__ == "__main__":
    main()
