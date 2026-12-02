"""
Ore Image Classification - Streamlit web app.
Final-year project, Department of ECE, VNIT Nagpur.

Upload an ore photo (or pick a test image), choose a trained model, and see the predicted
class, the probability for each class, and a Grad-CAM heatmap.
Run:  streamlit run app/streamlit_app.py
"""

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
from PIL import Image
import streamlit as st
from tensorflow import keras

from src.utils.config_loader import load_config
from src.data.dataset_loader import get_preprocessing_function
from src.explainability.gradcam import generate_gradcam, create_gradcam_overlay
from src.models.attention import CBAMBlock
from src.evaluation.robustness import apply_perturbation

st.set_page_config(page_title="Ore Image Classification", page_icon="🪨", layout="wide")


@st.cache_resource
def get_config():
    return load_config()


@st.cache_resource
def load_model_cached(checkpoint_path_str: str):
    # compile=False: the app only predicts, so the optimizer state is not needed (faster, less memory)
    return keras.models.load_model(checkpoint_path_str, custom_objects={"CBAMBlock": CBAMBlock}, compile=False)


def preprocess(img_arr, model_tag):
    """Model-specific preprocessing (EfficientNet: raw 0-255, MobileNets: [-1, 1], AlexNet: /255)."""
    prep_fn, rescale = get_preprocessing_function(model_tag)
    batch = np.expand_dims(img_arr.copy(), axis=0)
    return prep_fn(batch) if prep_fn is not None else batch * rescale


cfg = get_config()
classes = cfg["dataset"]["classes"]
models_dir = Path(cfg["paths"]["saved_models_dir"])

# Model name shown in the app -> (model tag used for preprocessing, checkpoint file)
# Test accuracies are from outputs/reports/model_comparison_table.csv (143 test images).
MODELS = {
    "EfficientNetB0 (82.52%)": ("EfficientNetB0", "EfficientNetB0_best.keras"),
    "MobileNetV2 (86.01%)": ("MobileNetV2", "MobileNetV2_best.keras"),
    "EfficientNetB0 + CBAM (82.52%)": ("EfficientNetB0_CBAM", "EfficientNetB0_CBAM_best.keras"),
    "MobileNet (81.82%)": ("MobileNet", "MobileNet_best.keras"),
    "AlexNet, trained from scratch (60.84%)": ("AlexNet", "AlexNet_final.keras"),
}

# Ensemble chosen on the VALIDATION set by experiments/ensemble_tta.py (test set used only once, to report it).
TAG_TO_CKPT = {tag: ck for tag, ck in MODELS.values()}
ENS_FILE = PROJECT_ROOT / "outputs" / "experiments" / "ensemble" / "best_ensemble.json"
ENSEMBLE = json.loads(ENS_FILE.read_text()) if ENS_FILE.exists() else None
OPTIONS = {}   # shown name -> (list of (tag, checkpoint), use mirror TTA)
if ENSEMBLE:
    short = {"EfficientNetB0": "EffNetB0", "EfficientNetB0_CBAM": "EffNetB0+CBAM", "MobileNetV2": "MobileNetV2",
             "MobileNet": "MobileNet"}
    ens_name = (f"Ensemble: {' + '.join(short.get(m, m) for m in ENSEMBLE['chosen_models'])}"
                f"{' + mirror' if ENSEMBLE['tta_horizontal_flip'] else ''} ({ENSEMBLE['test_accuracy']:.2f}%)")
    OPTIONS[ens_name] = ([(m, TAG_TO_CKPT[m]) for m in ENSEMBLE["chosen_models"]], ENSEMBLE["tta_horizontal_flip"])
for name, (tag, ck) in MODELS.items():
    OPTIONS[name] = ([(tag, ck)], False)


def predict_probs(img_arr, members, tta):
    """Average the softmax output of every member model (and of the mirrored image when tta=True)."""
    all_probs = []
    for tag, ck in members:
        m = load_model_cached(str(models_dir / ck))
        x = preprocess(img_arr, tag)
        p = m.predict(x, verbose=0)[0]
        if tta:
            p = (p + m.predict(x[:, :, ::-1, :], verbose=0)[0]) / 2
        all_probs.append(p)
    return np.mean(all_probs, axis=0)


st.sidebar.header("Settings")
chosen_model_name = st.sidebar.selectbox("Model", list(OPTIONS.keys()),
                                         help="The ensemble averages several models (slower, most accurate).")
members, use_tta = OPTIONS[chosen_model_name]
conf_threshold = st.sidebar.slider(
    "Low-confidence threshold", min_value=0.50, max_value=0.90, value=0.65, step=0.05,
    help="If the top probability is below this value, the result is marked as low confidence.")

st.sidebar.header("Robustness test")
st.sidebar.caption("Change the image on purpose and see if the prediction stays the same.")
brightness = st.sidebar.slider("Brightness change", -0.50, 0.50, 0.0, 0.05,
                               help="Adds this fraction of 255 to every pixel (negative = darker).")
noise = st.sidebar.slider("Noise level", 0.0, 0.20, 0.0, 0.01,
                          help="Standard deviation of random Gaussian noise, as a fraction of 255.")

st.title("Ore Image Classification")
st.caption("Final-year project · Department of Electronics and Communication Engineering · VNIT Nagpur")
st.info("Research prototype. Predictions are estimates from a single photo using models trained on 912 internet "
        "images (test accuracy: EfficientNetB0 82.5%, MobileNetV2 86.0%"
        + (f", ensemble {ENSEMBLE['test_accuracy']:.1f}%" if ENSEMBLE else "") + "). They are not a substitute for "
        "laboratory tests (e.g. XRD) or an expert geologist.")

tab_predict, tab_results = st.tabs(["Predict", "Model results"])

with tab_predict:
    col_input, col_pred = st.columns([1, 1.2])

    with col_input:
        st.subheader("1. Input image")
        upload_mode = st.radio("Image source", ["Upload a photo", "Use a test image"], horizontal=True)
        input_img, true_label = None, None
        if upload_mode == "Upload a photo":
            uploaded_file = st.file_uploader("Ore photo (JPG or PNG)", type=["jpg", "jpeg", "png"])
            if uploaded_file is not None:
                input_img = Image.open(uploaded_file).convert("RGB")
        else:
            test_dir = Path(cfg["dataset"]["test_dir"])
            sample_options = list(test_dir.glob("*/*.*"))[:14]
            sample_names = [f"{p.parent.name} ({p.name})" for p in sample_options]
            selected_idx = st.selectbox("Test image", range(len(sample_names)), format_func=lambda i: sample_names[i])
            chosen_path = sample_options[selected_idx]
            input_img = Image.open(chosen_path).convert("RGB")
            true_label = chosen_path.parent.name
        if input_img is not None:
            st.image(input_img, caption=f"True class: {true_label}" if true_label else "Uploaded image",
                     use_container_width=True)

    with col_pred:
        st.subheader("2. Prediction")
        if input_img is not None:
            with st.spinner("Running the model..."):
                original_arr = np.array(input_img.resize((224, 224)), dtype=np.float32)
                img_arr = original_arr
                changed = brightness != 0.0 or noise > 0.0
                if changed:  # robustness test: apply the chosen changes before predicting
                    np.random.seed(0)
                    if brightness != 0.0:
                        img_arr = apply_perturbation(img_arr, "brightness", brightness)
                    if noise > 0.0:
                        img_arr = apply_perturbation(img_arr, "gaussian_noise", noise)
                probs = predict_probs(img_arr, members, use_tta)   # softmax output, sums to 1
                top_idx = int(np.argmax(probs))
                pred_class = classes[top_idx]
                top_conf = float(probs[top_idx])

                if top_conf >= conf_threshold:
                    st.success(f"Predicted class: **{pred_class.capitalize()}**  (confidence {top_conf * 100:.1f}%)")
                else:
                    st.warning(f"Predicted class: **{pred_class.capitalize()}**  (confidence {top_conf * 100:.1f}%). "
                               f"Low confidence: below {conf_threshold * 100:.0f}%, so check this image manually.")

                top3 = np.argsort(probs)[::-1][:3]
                st.markdown("**Top-3 predictions**")
                st.table(pd.DataFrame({"Rank": [1, 2, 3], "Class": [classes[i].capitalize() for i in top3],
                                       "Probability (%)": [f"{probs[i] * 100:.1f}" for i in top3]}).set_index("Rank"))

                if changed:
                    orig_probs = predict_probs(original_arr, members, use_tta)
                    o_idx = int(np.argmax(orig_probs))
                    same = "same class" if o_idx == top_idx else "**prediction changed**"
                    c1, c2 = st.columns(2)
                    c1.image(np.uint8(original_arr), caption=f"Original: {classes[o_idx]} ({orig_probs[o_idx] * 100:.1f}%)",
                             use_container_width=True)
                    c2.image(np.uint8(np.clip(img_arr, 0, 255)), caption=f"Changed: {pred_class} ({top_conf * 100:.1f}%)",
                             use_container_width=True)
                    st.caption(f"Robustness test (brightness {brightness:+.2f}, noise {noise:.2f}): {same}.")

                df_probs = pd.DataFrame({"Class": [c.capitalize() for c in classes],
                                         "Probability (%)": probs * 100}).set_index("Class")
                st.bar_chart(df_probs, horizontal=True)

                st.subheader("3. Grad-CAM heatmap")
                shown = np.uint8(np.clip(img_arr, 0, 255))
                if len(members) == 1:
                    tag, ck = members[0]
                    try:
                        heatmap, _ = generate_gradcam(preprocess(img_arr, tag), load_model_cached(str(models_dir / ck)),
                                                      pred_index=top_idx)
                        c1, c2 = st.columns(2)
                        c1.image(heatmap, caption="Heatmap", use_container_width=True, clamp=True)
                        c2.image(create_gradcam_overlay(shown, heatmap, alpha=0.45), caption="Heatmap on the image",
                                 use_container_width=True)
                    except Exception as e:
                        st.warning(f"Grad-CAM could not be computed for this model: {e}")
                else:   # ensemble: one heatmap per member model, all for the ensemble's predicted class
                    cols = st.columns(len(members))
                    for col, (tag, ck) in zip(cols, members):
                        try:
                            heatmap, _ = generate_gradcam(preprocess(img_arr, tag),
                                                          load_model_cached(str(models_dir / ck)), pred_index=top_idx)
                            col.image(create_gradcam_overlay(shown, heatmap, alpha=0.45), caption=tag,
                                      use_container_width=True)
                        except Exception as e:
                            col.warning(f"{tag}: Grad-CAM failed ({e})")
                st.caption("Red/yellow areas influenced this prediction the most. This shows where the model "
                           "looked; it does not prove the prediction is correct.")

with tab_results:
    st.subheader("Test results (143 test images)")
    table_path = Path(cfg["paths"]["reports_dir"]) / "model_comparison_table.csv"
    if table_path.exists():
        st.dataframe(pd.read_csv(table_path), use_container_width=True, hide_index=True)
    chart_path = Path(cfg["paths"]["plots_dir"]) / "model_comparison_barchart.png"
    if chart_path.exists():
        st.image(str(chart_path), caption="Accuracy and F1-score of the five models", use_container_width=True)
    if ENSEMBLE:
        st.subheader("Ensemble (best result)")
        st.markdown(
            f"Every combination of the four pretrained models, with and without the mirrored image, was scored on the "
            f"**validation** set (138 images). The best one, **{' + '.join(ENSEMBLE['chosen_models'])}**"
            f"{' with mirror test-time augmentation' if ENSEMBLE['tta_horizontal_flip'] else ''}, was then run once on "
            f"the test set: **{ENSEMBLE['test_accuracy']:.2f}% accuracy**, macro F1 {ENSEMBLE['test_macro_f1']:.2f}% "
            f"(best single model, MobileNetV2: 86.01%).")
        combos = ENS_FILE.parent / "all_combinations.csv"
        if combos.exists():
            df_c = pd.read_csv(combos).sort_values(["val_acc", "val_macro_f1"], ascending=False).head(8)
            st.dataframe(df_c, use_container_width=True, hide_index=True)
            st.caption("Sorted by validation accuracy. The test columns are shown for transparency; they were not used "
                       "to choose the ensemble.")

    exp_dir = PROJECT_ROOT / "outputs" / "experiments"
    cal_path = exp_dir / "calibration" / "calibration_summary.csv"
    if cal_path.exists():
        st.subheader("Confidence calibration (temperature scaling)")
        st.markdown("A temperature T is fitted on the validation set; the expected calibration error (ECE) is then "
                    "measured on the test set. Lower ECE means the confidence values can be trusted more. Accuracy "
                    "does not change.")
        cal = pd.read_csv(cal_path)[["Model", "Fitted temperature T", "Test accuracy (%)", "ECE before (%)",
                                     "ECE after (%)"]]
        st.dataframe(cal, use_container_width=True, hide_index=True)
    sel_path = exp_dir / "calibration" / "selective_prediction.csv"
    if sel_path.exists():
        st.subheader("Low-confidence check (threshold 65%)")
        sel = pd.read_csv(sel_path)
        st.dataframe(sel[sel["Probabilities"] == "uncalibrated"].drop(columns=["Probabilities"]),
                     use_container_width=True, hide_index=True)
        st.caption("Coverage = share of test images accepted; the rest are flagged for manual checking.")
    rob_path = exp_dir / "robustness" / "robustness_summary.csv"
    if rob_path.exists():
        st.subheader("Robustness: test accuracy (%) on changed images")
        rob = pd.read_csv(rob_path).drop(columns=["Perturbation Type", "Severity"])
        rob.columns = [c.replace(" Accuracy (%)", "") for c in rob.columns]
        st.dataframe(rob, use_container_width=True, hide_index=True)
        curves = exp_dir / "robustness" / "jpeg_resolution_curves.png"
        if curves.exists():
            st.image(str(curves), caption="Accuracy under JPEG compression and lower resolution",
                     use_container_width=True)
