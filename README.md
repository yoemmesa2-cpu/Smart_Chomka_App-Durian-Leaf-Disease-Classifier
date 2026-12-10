# Smart-Chomka: AI Dectects Leaf Disease Classifier

DurianGuard is a machine learning project that classifies durian leaf images into five dataset classes. It includes a trained PyTorch model, a Streamlit demo, and a notebook for data preparation, training, and evaluation.

![Python](https://img.shields.io/badge/Made%20with-Python-3776AB?logo=python&logoColor=blue)
![Jupyter](https://img.shields.io/badge/Made%20with-Jupyter-F37626?logo=jupyter&logoColor=orange)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=pink)
![OpenCV](https://img.shields.io/badge/Made%20with-OpenCV-5C3EE8?logo=opencv&logoColor=yellow)

## Try the app

### [Open the live DurianGuard demo](https://smart-chomka.vercel.app/)

Upload a clear photo of a durian leaf to see the model's top prediction and confidence scores. No installation is needed to try the hosted app.

> The model is an educational classifier, not a confirmed plant disease diagnosis. Its predictions are limited to the five classes below; consult a local agricultural specialist before making treatment decisions.

## What it predicts

- Algal leaf spot (`ALGAL_LEAF_SPOT`)
- Alocaridara attack (`ALLOCARIDARA_ATTACK`)
- Healthy leaf (`HEALTHY_LEAF`)
- Leaf blight (`LEAF_BLIGHT`)
- Phomopsis leaf spot (`PHOMOPSIS_LEAF_SPOT`)

The class names are loaded from the model checkpoint rather than hard-coded in the training pipeline.

## Model

The project compares EfficientNet-B0, MobileNetV3-Small, and ResNet18. The deployment checkpoint is EfficientNet-B0, selected by validation macro F1. The saved model metadata reports a validation macro F1 of 0.9695 and a test macro F1 of 0.9536. These results are from the provided dataset split and may not reflect performance on photos taken in the field.

## Run the demo locally

Requirements: Python 3.10 or newer.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
streamlit run app\streamlit_app.py
```

The app uses `deployment/best_model.pt` by default. Upload a JPG, JPEG, PNG, or WEBP image. If PowerShell blocks virtual-environment activation, run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` and activate again.

## Project contents

- `app/streamlit_app.py` - Streamlit image upload and prediction interface
- `src/durianguard/` - model, data transforms, training, and prediction code
- `deployment/` - selected model checkpoint and metadata for the demo
- `DurianGuard_Durian_Leaf_Disease_Model.ipynb` - notebook for cleaning, exploration, training, evaluation, error analysis, and model comparison
- `reports/` - dataset preparation reports and model comparison results
- `outputs/` - training checkpoints, metrics, and plots for each model

## Train the model

Install the dependencies and package as described above. Download and extract the [Kaggle Durian Leaf Disease Dataset](https://www.kaggle.com/datasets/cthng123/durian-leaf-disease-dataset) under `data/`. The training data should have class folders beneath `train`, `val`, and `test`, for example:

```text
data/DLD_FinalDataset_224_spit/train/<CLASS_NAME>/
data/DLD_FinalDataset_224_spit/val/<CLASS_NAME>/
data/DLD_FinalDataset_224_spit/test/<CLASS_NAME>/
```

You can also open the notebook in Jupyter or Google Colab and follow its cells. To train from the command line:

```powershell
python -m durianguard.train `
  --data-dir data\DLD_FinalDataset_224_spit `
  --output-dir outputs\efficientnet_b0 `
  --model efficientnet_b0 `
  --epochs 25 `
  --batch-size 32 `
  --lr 0.0003 `
  --class-weights
```

If your extracted dataset folder is named `DLD_FinalDataset_224_split`, substitute that name in `--data-dir`.

Training writes the best and final checkpoints, class names, training history, evaluation metrics, confusion matrix, and training curves to the selected output directory.

## Predict an image from the command line

```powershell
python -m durianguard.predict `
  --model-path deployment\best_model.pt `
  --image path\to\leaf.jpg `
  --top-k 3
```

## Dataset and evaluation notes

The notebook documents dataset cleaning, train/validation/test splitting, model evaluation, and prediction error analysis. For real farm use, evaluate on additional field photos captured under varied lighting, backgrounds, devices, and growing conditions. Dataset test scores alone do not establish performance in those settings.
