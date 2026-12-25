"""Load a trusted trained model and classify a new Arabic text."""
from pathlib import Path
import joblib
import sklearn
from preprocessing import MIN_ARABIC_WORDS, tokenize_arabic

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "model.joblib"


def load_bundle(path=MODEL_PATH):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError("Run training.ipynb through Model Saving first.")
    # Joblib files can execute code on loading. Only use a trusted team artifact.
    bundle = joblib.load(path)
    if bundle["sklearn_version"] != sklearn.__version__:
        raise RuntimeError(f"Install scikit-learn=={bundle['sklearn_version']} to match training.")
    return bundle


def predict_text(bundle, text):
    if len(tokenize_arabic(text)) < MIN_ARABIC_WORDS:
        raise ValueError(f"Enter at least {MIN_ARABIC_WORDS} Arabic words.")
    label = int(bundle["pipeline"].predict([text])[0])
    return {0: "Human", 1: "AI Generated"}[label]


if __name__ == "__main__":
    bundle = load_bundle()
    print("Model:", bundle["best_model"])
    while True:
        text = input("Enter Arabic text (empty to exit): ").strip()
        if not text:
            break
        try:
            print("Prediction:", predict_text(bundle, text))
            print("This is a prediction, not proof of authorship.")
        except ValueError as exc:
            print(exc)
