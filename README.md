# Ore Image Classification using Machine Learning

Final-year B.Tech project, Department of Electronics and Communication Engineering, VNIT Nagpur.
Student: Rongali Pravalika (BT22ECE029) · Supervisor: Dr. Vipin Kamble

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/pravalika-rongali/ore-image-classification/blob/main/colab/Ore_Classification_Detailed_Colab.ipynb)

Classifies photographs of seven ore minerals (**biotite, bornite, chrysocolla, malachite, muscovite, pyrite, quartz**)
with transfer learning. The main model is **EfficientNetB0** (ImageNet weights, custom head, two-phase training), compared
with MobileNetV2, MobileNet, EfficientNetB0 + CBAM and an AlexNet-style network trained from scratch. The project also
covers Grad-CAM explanations, confidence calibration, robustness to image degradations, an ore-focusing preprocessing
step (GrabCut + hand removal + softened background) and a Streamlit web application.

## Results (143 unseen test images, 70/15/15 split of 912 images)

| Model | Accuracy (%) | Weighted F1 (%) | Macro F1 (%) | Parameters |
|---|---|---|---|---|
| **EfficientNetB0 (main model)** | **82.52** | 82.44 | 80.01 | 4.38 M |
| EfficientNetB0 + CBAM | 82.52 | 82.38 | 81.07 | 4.59 M |
| MobileNetV2 | 86.01 | 85.94 | 83.06 | 2.59 M |
| MobileNet | 81.82 | 81.79 | 80.14 | 3.50 M |
| AlexNet-style (from scratch) | 60.84 | 57.27 | 47.22 | 5.88 M |

Source: `outputs/reports/all_models_metrics.json`. Each model was trained once (seed 42); re-training EfficientNetB0
reproduced exactly the same result.

* **Best result, ensemble:** averaging EfficientNetB0 + MobileNetV2 + MobileNet, each also run on the mirrored image
  (test-time augmentation), gives **87.41%** test accuracy (macro F1 85.11%, weighted F1 87.49%). This combination was
  chosen on the *validation* set only, out of every combination of the four pretrained models with and without the
  mirror; the test set was used once (`experiments/ensemble_tta.py`, `outputs/experiments/ensemble/`). It is about
  3× slower than one model, and the gain over MobileNetV2 alone (+1.4 points, 2 images) is small for a 143-image test set.
* **Ablation on the same split** (`experiments/review_experiments.py`, `outputs/experiments/review/`): with the old
  double scaling (pixels ÷255 before EfficientNet, which divides again) EfficientNetB0 collapses to 25.17%; with the
  correct input, training only the head gives 82.52%, and adding fine-tuning gives the same 82.52%. The fix caused the
  gain. The old "~67%" was validation accuracy on a different split and is not compared.
* **Run-to-run variation:** MobileNetV2 trained again from a fresh start gave 82.52% (reported 86.01%), so differences of
  a few points between models are not reliable from single runs.
* **Class weights** changed accuracy by one test image or less; **AlexNet** trained longer (up to 60 epochs) reaches
  79.72% instead of 60.84% after 20 epochs.
* **Calibration:** temperature scaling (fitted on validation) lowers EfficientNetB0's expected calibration error from
  6.83% to 3.99% on the test set (`outputs/experiments/calibration/`).
* **Low-confidence check:** rejecting predictions below 65% confidence flags 13.3% of test images and raises accuracy
  on the rest from 82.5% to 88.7%.
* **Robustness:** blur has little effect; strong noise (71.3%) and especially low resolution (57.3% at 1/8 size) reduce
  EfficientNetB0's accuracy (`outputs/experiments/robustness/`).
* **Note:** the "~67%" reported at an earlier evaluation was the *validation* accuracy of an older Colab run whose
  images were normalised twice (`rescale=1/255` plus EfficientNet's own rescaling); see the notebook for details.

## Run it

**Google Colab (no setup):** click the badge above, choose *Runtime → Change runtime type → T4 GPU*, then
*Runtime → Run all*. The notebook clones this repository, so nothing needs to be uploaded.

**Locally (Python 3.11):**

```bash
pip install -r requirements.txt
python tests/test_dataset.py                        # dataset integrity tests
python run_full_comparison_experiments.py           # train and evaluate the five models
python experiments/run_calibration_robustness.py    # calibration and robustness tests
python experiments/ensemble_tta.py                  # ensemble + mirror TTA, chosen on validation
python experiments/review_experiments.py EfficientNetB0 abl_bug2   # ablation / class weights / longer AlexNet
python experiments/ood_main_models.py               # non-ore (unknown) inputs vs the 65% threshold
streamlit run app/streamlit_app.py                  # web app (needs the trained models in outputs/saved_models)
```

`configs/config.yaml` contains absolute paths (`e:/FYP/...`); change them to your folder when running locally.
Trained model files (`*.keras`) are not stored in this repository because of their size; the scripts and the
notebook re-create them.

## Repository structure

| Path | Contents |
|---|---|
| `dataset_split_70_15_15/` | Train / validation / test images, one folder per class |
| `src/` | Data loading, models (CBAM, ECA), ore focusing, Grad-CAM, calibration, robustness |
| `run_full_comparison_experiments.py` | Trains and evaluates the five models |
| `experiments/` | Calibration/robustness runner, Colab notebook builders, checks |
| `colab/` | Google Colab notebooks |
| `app/streamlit_app.py` | Web application |
| `outputs/` | Reports, plots, Grad-CAM images, calibration and robustness results |
| `train.py`, `model.py`, `results/` ... | Separate MobileNetV3-Small + SE / ECA / CBAM study (60/20/20 split) |
| `tests/` | Dataset integrity tests |

## Dataset

Minerals Identification Dataset by K. Asiedu Brempong on Kaggle (CC0 public domain):
https://www.kaggle.com/datasets/asiedubrempong/minerals-identification-dataset
