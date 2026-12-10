from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from durianguard.data import build_eval_transform  # noqa: E402
from durianguard.model import load_checkpoint  # noqa: E402


DISEASE_NOTES = {
    "ALGAL_LEAF_SPOT": "Inspect humidity and canopy airflow. Remove heavily infected leaves and consult local agronomy guidance for approved treatment.",
    "ALLOCARIDARA_ATTACK": "Check for insect activity on leaf surfaces and nearby shoots. Confirm with field inspection before spraying.",
    "HEALTHY_LEAF": "No visible disease class detected by the model. Continue routine monitoring.",
    "LEAF_BLIGHT": "Separate affected samples, improve sanitation, and ask an agronomist to confirm whether fungal or bacterial control is needed.",
    "PHOMOPSIS_LEAF_SPOT": "Look for small circular lesions and monitor spread. Prune infected material when recommended by local extension advice.",
}


def main() -> None:
    st.set_page_config(page_title="DurianGuard", layout="centered")
    st.title("DurianGuard")
    st.caption("Durian leaf disease detection")

    deployment_model = ROOT / "deployment" / "best_model.pt"
    experiment_model = ROOT / "outputs" / "efficientnet_b0" / "best_model.pt"
    default_model = deployment_model if deployment_model.exists() else experiment_model
    model_path = Path(
        st.text_input(
            "Model checkpoint",
            value=str(default_model),
        )
    )

    uploaded = st.file_uploader("Leaf image", type=["jpg", "jpeg", "png", "webp"])
    if not uploaded:
        return

    image = Image.open(uploaded).convert("RGB")
    st.image(image, caption="Uploaded leaf", use_container_width=True)

    if not model_path.exists():
        st.error(f"Model not found: {model_path}")
        return

    with st.spinner("Analyzing leaf image..."):
        predictions = predict(image, model_path)

    top = predictions[0]
    st.metric("Prediction", top["class_name"], f"{top['probability'] * 100:.1f}%")

    note = DISEASE_NOTES.get(top["class_name"].upper())
    if note:
        st.info(note)

    st.subheader("Confidence")
    for item in predictions:
        st.progress(
            item["probability"],
            text=f"{item['class_name']}: {item['probability'] * 100:.1f}%",
        )


@st.cache_resource
def cached_model(model_path: str):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, checkpoint = load_checkpoint(model_path, map_location=device)
    model.to(device)
    model.eval()
    return model, checkpoint, device


@torch.no_grad()
def predict(image: Image.Image, model_path: Path) -> list[dict[str, float | str]]:
    model, checkpoint, device = cached_model(str(model_path))
    transform = build_eval_transform(int(checkpoint.get("img_size", 224)))
    class_names = checkpoint["class_names"]

    tensor = transform(image).unsqueeze(0).to(device)
    probabilities = torch.softmax(model(tensor), dim=1).squeeze(0)
    scores, indices = torch.topk(probabilities, k=min(5, len(class_names)))

    return [
        {
            "class_name": class_names[index],
            "probability": float(score),
        }
        for score, index in zip(scores.cpu(), indices.cpu())
    ]


if __name__ == "__main__":
    main()
