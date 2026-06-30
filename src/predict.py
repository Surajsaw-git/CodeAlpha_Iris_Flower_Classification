"""
predict.py
==========
CodeAlpha Internship — Task 1: Iris Flower Classification

Purpose:
    Inference script for real-time prediction using the saved best model.
    Accepts flower measurements and returns the predicted species with
    confidence probabilities.

Usage:
    # Predict with custom measurements
    python src/predict.py --sepal_length 5.1 --sepal_width 3.5 \
                          --petal_length 1.4 --petal_width 0.2

    # Run batch prediction demo
    python src/predict.py --demo

    # Run interactive mode
    python src/predict.py --interactive

Author: CodeAlpha Intern
Date  : June 2025
"""

# ---------------------------------------------------------------------------
# Standard Library Imports
# ---------------------------------------------------------------------------
import sys
import json
import logging
import argparse
from pathlib import Path
from datetime import datetime

# ---------------------------------------------------------------------------
# Third-Party Imports
# ---------------------------------------------------------------------------
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------------
# Path Configuration
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR   = PROJECT_ROOT / "models"
OUTPUTS_DIR  = PROJECT_ROOT / "outputs"
SCREENSHOTS_DIR = PROJECT_ROOT / "screenshots"

# ---------------------------------------------------------------------------
# Logging Configuration
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("predict")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
CLASS_NAMES = ["setosa", "versicolor", "virginica"]
FEATURE_NAMES = [
    "sepal_length_cm",
    "sepal_width_cm",
    "petal_length_cm",
    "petal_width_cm",
]
SPECIES_COLORS = {
    "setosa": "#E74C3C",
    "versicolor": "#2ECC71",
    "virginica": "#3498DB",
}

# Typical Iris measurement ranges for validation
FEATURE_RANGES = {
    "sepal_length_cm": (4.0, 8.0),
    "sepal_width_cm":  (2.0, 4.5),
    "petal_length_cm": (1.0, 7.0),
    "petal_width_cm":  (0.1, 2.6),
}


# ===========================================================================
# MODEL LOADING
# ===========================================================================

def load_model_and_scaler() -> tuple:
    """
    Load the saved best model and StandardScaler from models/ directory.

    Returns:
        tuple: (model, scaler) — loaded scikit-learn model and scaler.

    Raises:
        FileNotFoundError: If model or scaler files are not found.
    """
    model_path  = MODELS_DIR / "best_model.pkl"
    scaler_path = MODELS_DIR / "scaler.pkl"

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model not found: {model_path}\n"
            "Please run 'python src/train.py' first."
        )
    if not scaler_path.exists():
        raise FileNotFoundError(
            f"Scaler not found: {scaler_path}\n"
            "Please run 'python src/train.py' first."
        )

    model  = joblib.load(model_path)
    scaler = joblib.load(scaler_path)

    logger.info(f"Model loaded  : {type(model).__name__}")
    logger.info(f"Scaler loaded : StandardScaler")
    return model, scaler


# ===========================================================================
# INPUT VALIDATION
# ===========================================================================

def validate_input(measurements: dict) -> None:
    """
    Validate that input measurements are within realistic Iris feature ranges.

    Args:
        measurements (dict): {feature_name: float_value}

    Raises:
        ValueError: If any measurement is outside the expected range.
    """
    for feature, value in measurements.items():
        lo, hi = FEATURE_RANGES[feature]
        if not (lo <= value <= hi):
            logger.warning(
                f"Warning: {feature} = {value:.2f} is outside the typical "
                f"Iris range [{lo}, {hi}]. Prediction may be unreliable."
            )


# ===========================================================================
# PREDICTION
# ===========================================================================

def predict_species(measurements: dict, model, scaler) -> dict:
    """
    Predict the Iris species for given flower measurements.

    Args:
        measurements (dict): Feature name -> value (in cm).
        model       : Fitted scikit-learn classifier.
        scaler      : Fitted StandardScaler.

    Returns:
        dict: Prediction results including class, confidence, and probabilities.

    Raises:
        ValueError: If measurements dictionary is incomplete.
    """
    # Build feature vector in correct order
    for feat in FEATURE_NAMES:
        if feat not in measurements:
            raise ValueError(f"Missing feature: {feat}")

    X = np.array([[measurements[feat] for feat in FEATURE_NAMES]])
    X_scaled = scaler.transform(X)

    # Prediction
    pred_class = model.predict(X_scaled)[0]
    pred_name  = CLASS_NAMES[pred_class]

    # Probabilities
    try:
        probabilities = model.predict_proba(X_scaled)[0]
        prob_dict     = {CLASS_NAMES[i]: round(float(p), 6)
                         for i, p in enumerate(probabilities)}
        confidence    = round(float(probabilities[pred_class]), 6)
    except AttributeError:
        # Model does not support predict_proba
        prob_dict  = {name: 1.0 if name == pred_name else 0.0
                      for name in CLASS_NAMES}
        confidence = 1.0

    result = {
        "predicted_class"    : pred_name,
        "predicted_class_id" : int(pred_class),
        "confidence"         : confidence,
        "probabilities"      : prob_dict,
        "input_features"     : {feat: round(measurements[feat], 4)
                                 for feat in FEATURE_NAMES},
        "model_type"         : type(model).__name__,
        "timestamp"          : datetime.now().isoformat(),
    }
    return result


def format_prediction_output(result: dict) -> str:
    """
    Format prediction result as a human-readable string.

    Args:
        result (dict): Prediction result from predict_species().

    Returns:
        str: Formatted output string.
    """
    lines = [
        "",
        "=" * 55,
        "  🌸  IRIS FLOWER PREDICTION RESULT",
        "=" * 55,
        f"  Predicted Species  : {result['predicted_class'].upper()}",
        f"  Confidence         : {result['confidence']*100:.2f}%",
        f"  Model              : {result['model_type']}",
        "",
        "  Input Features:",
        f"    Sepal Length : {result['input_features']['sepal_length_cm']:.2f} cm",
        f"    Sepal Width  : {result['input_features']['sepal_width_cm']:.2f} cm",
        f"    Petal Length : {result['input_features']['petal_length_cm']:.2f} cm",
        f"    Petal Width  : {result['input_features']['petal_width_cm']:.2f} cm",
        "",
        "  Class Probabilities:",
    ]
    for species, prob in result["probabilities"].items():
        bar_len = int(prob * 30)
        bar     = "█" * bar_len + "░" * (30 - bar_len)
        lines.append(f"    {species:<12} : {bar} {prob*100:.2f}%")

    lines += [
        "=" * 55,
        "",
    ]
    return "\n".join(lines)


# ===========================================================================
# DEMO MODE — Batch Predictions
# ===========================================================================

DEMO_SAMPLES = [
    # Typical Setosa
    {"sepal_length_cm": 5.1, "sepal_width_cm": 3.5,
     "petal_length_cm": 1.4, "petal_width_cm": 0.2,
     "true_species": "setosa"},
    # Typical Versicolor
    {"sepal_length_cm": 6.0, "sepal_width_cm": 2.7,
     "petal_length_cm": 4.1, "petal_width_cm": 1.3,
     "true_species": "versicolor"},
    # Typical Virginica
    {"sepal_length_cm": 6.7, "sepal_width_cm": 3.1,
     "petal_length_cm": 5.6, "petal_width_cm": 2.4,
     "true_species": "virginica"},
    # Edge case — borderline Versicolor/Virginica
    {"sepal_length_cm": 6.2, "sepal_width_cm": 2.8,
     "petal_length_cm": 4.8, "petal_width_cm": 1.8,
     "true_species": "virginica"},
    # Small Setosa
    {"sepal_length_cm": 4.6, "sepal_width_cm": 3.4,
     "petal_length_cm": 1.4, "petal_width_cm": 0.3,
     "true_species": "setosa"},
]


def run_demo(model, scaler) -> None:
    """
    Run batch predictions on demo samples and display results.
    Also generates and saves the prediction_demo.png figure.

    Args:
        model  : Fitted scikit-learn classifier.
        scaler : Fitted StandardScaler.
    """
    logger.info("Running demo batch predictions ...")
    demo_results = []

    for i, sample in enumerate(DEMO_SAMPLES, 1):
        true_species = sample.pop("true_species")
        validate_input(sample)
        result = predict_species(sample, model, scaler)
        sample["true_species"] = true_species  # restore

        correct = "✓" if result["predicted_class"] == true_species else "✗"
        print(f"\n[Sample {i}] True: {true_species:<12} {correct}")
        print(format_prediction_output(result))
        demo_results.append({
            "sample_id"    : i,
            "true_species" : true_species,
            "result"       : result,
        })

    # Generate prediction_demo.png
    generate_prediction_demo_plot(demo_results)


def generate_prediction_demo_plot(demo_results: list) -> None:
    """
    Generate a visualization showing demo predictions vs true labels.

    Args:
        demo_results (list): List of demo result dictionaries.
    """
    n = len(demo_results)
    fig, axes = plt.subplots(1, n, figsize=(4 * n, 5))
    if n == 1:
        axes = [axes]

    for ax, res in zip(axes, demo_results):
        probs    = res["result"]["probabilities"]
        species  = list(probs.keys())
        values   = [probs[s] for s in species]
        colors   = [SPECIES_COLORS[s] for s in species]

        bars = ax.bar(species, values, color=colors, edgecolor="white",
                      linewidth=1.5, width=0.5)

        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width()/2,
                    bar.get_height() + 0.01,
                    f"{val*100:.1f}%",
                    ha="center", va="bottom", fontsize=9, fontweight="bold")

        true_sp  = res["true_species"]
        pred_sp  = res["result"]["predicted_class"]
        correct  = "✓" if pred_sp == true_sp else "✗"
        title_color = "#27AE60" if pred_sp == true_sp else "#E74C3C"

        ax.set_title(f"Sample {res['sample_id']} {correct}\nTrue: {true_sp}\n"
                     f"Pred: {pred_sp}",
                     fontsize=10, color=title_color, fontweight="bold")
        ax.set_ylabel("Probability" if res == demo_results[0] else "")
        ax.set_ylim(0, 1.15)
        ax.tick_params(axis="x", labelsize=8, rotation=15)
        ax.set_facecolor("#F8F9FA")

    fig.suptitle("Iris Prediction Demo — Model Confidence by Class",
                 fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()

    # Save to both outputs and screenshots
    for save_dir in [OUTPUTS_DIR, SCREENSHOTS_DIR]:
        save_dir.mkdir(exist_ok=True)
        out_path = save_dir / "prediction_demo.png"
        plt.savefig(out_path, dpi=150, bbox_inches="tight")
        logger.info(f"  -> {out_path} saved")

    plt.close()


# ===========================================================================
# INTERACTIVE MODE
# ===========================================================================

def run_interactive(model, scaler) -> None:
    """
    Interactive command-line prediction mode.
    Prompts user to enter flower measurements and displays prediction.

    Args:
        model  : Fitted scikit-learn classifier.
        scaler : Fitted StandardScaler.
    """
    print("\n" + "=" * 55)
    print("  🌸  IRIS FLOWER CLASSIFIER — INTERACTIVE MODE")
    print("=" * 55)
    print("  Enter flower measurements in centimeters.")
    print("  Type 'quit' to exit.\n")

    while True:
        try:
            measurements = {}
            prompts = {
                "sepal_length_cm": "  Sepal Length (cm) [4.0–8.0]: ",
                "sepal_width_cm" : "  Sepal Width  (cm) [2.0–4.5]: ",
                "petal_length_cm": "  Petal Length (cm) [1.0–7.0]: ",
                "petal_width_cm" : "  Petal Width  (cm) [0.1–2.6]: ",
            }

            for feat, prompt in prompts.items():
                val = input(prompt).strip()
                if val.lower() == "quit":
                    print("  Goodbye! 🌸\n")
                    return
                measurements[feat] = float(val)

            validate_input(measurements)
            result = predict_species(measurements, model, scaler)
            print(format_prediction_output(result))

        except ValueError as e:
            print(f"  Invalid input: {e}. Please enter a number.\n")
        except KeyboardInterrupt:
            print("\n  Goodbye! 🌸\n")
            break


# ===========================================================================
# CLI ARGUMENT PARSING
# ===========================================================================

def parse_args() -> argparse.Namespace:
    """
    Parse command-line arguments.

    Returns:
        argparse.Namespace: Parsed arguments.
    """
    parser = argparse.ArgumentParser(
        description="Iris Flower Classifier — Inference Script",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python src/predict.py --demo
  python src/predict.py --interactive
  python src/predict.py --sepal_length 5.1 --sepal_width 3.5 \\
                         --petal_length 1.4 --petal_width 0.2
        """,
    )
    parser.add_argument("--sepal_length", type=float, metavar="FLOAT",
                        help="Sepal length in cm (e.g., 5.1)")
    parser.add_argument("--sepal_width", type=float, metavar="FLOAT",
                        help="Sepal width in cm (e.g., 3.5)")
    parser.add_argument("--petal_length", type=float, metavar="FLOAT",
                        help="Petal length in cm (e.g., 1.4)")
    parser.add_argument("--petal_width", type=float, metavar="FLOAT",
                        help="Petal width in cm (e.g., 0.2)")
    parser.add_argument("--demo", action="store_true",
                        help="Run batch demo predictions on 5 sample flowers")
    parser.add_argument("--interactive", action="store_true",
                        help="Run interactive prediction mode")
    parser.add_argument("--json", action="store_true",
                        help="Output result as JSON")
    return parser.parse_args()


# ===========================================================================
# MAIN
# ===========================================================================

def main() -> None:
    """Main entry point for the prediction script."""
    args = parse_args()

    try:
        model, scaler = load_model_and_scaler()

        if args.demo:
            run_demo(model, scaler)

        elif args.interactive:
            run_interactive(model, scaler)

        elif all([args.sepal_length, args.sepal_width,
                  args.petal_length, args.petal_width]):
            measurements = {
                "sepal_length_cm": args.sepal_length,
                "sepal_width_cm" : args.sepal_width,
                "petal_length_cm": args.petal_length,
                "petal_width_cm" : args.petal_width,
            }
            validate_input(measurements)
            result = predict_species(measurements, model, scaler)

            if args.json:
                print(json.dumps(result, indent=2))
            else:
                print(format_prediction_output(result))

        else:
            # Default: run demo
            logger.info("No arguments provided. Running demo mode ...")
            run_demo(model, scaler)

    except FileNotFoundError as e:
        logger.error(str(e))
        sys.exit(1)
    except Exception as e:
        logger.error(f"Prediction failed: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
