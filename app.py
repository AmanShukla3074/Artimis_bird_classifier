"""Streamlit web demo for the Artimis Bird Species Classifier."""

from pathlib import Path

import pandas as pd
import streamlit as st
import torch
from PIL import Image

from predict import MODEL_SPECS, load_class_names, load_model, predict_image

st.set_page_config(page_title="Artimis Bird Species Classifier", page_icon="🦅", layout="wide")

SPECIES_INFO = {
    "Common-Moorhen": ("Gallinula chloropus", "Wetland rail with slate-gray plumage, red frontal shield, and yellow-tipped bill."),
    "black_winged_kite": ("Elanus caeruleus", "Small raptor with pale gray upperparts, black shoulder patches, and bright red eyes."),
    "brahminy_kite": ("Haliastur indus", "Medium-sized raptor with rich chestnut body and contrasting white head and breast."),
    "brahminy_starling": ("Sturnia pagodarum", "Songbird with warm buff underparts, black cap/crest, and yellow-tipped blue bill."),
    "common_crane": ("Grus grus", "Tall migratory crane with slate-gray plumage, black-and-white neck stripe, and red crown."),
    "common_kingfisher": ("Alcedo atthis", "Compact kingfisher with brilliant turquoise-blue upperparts and rufous-orange underparts."),
    "egyptian_vulture": ("Neophron percnopterus", "Small Old World vulture with white plumage, black flight feathers, and bare yellow face."),
    "greater_flamingo": ("Phoenicopterus roseus", "Largest flamingo species with pale pink plumage and a pink bill with a black tip."),
    "indian_golden_oriole": ("Oriolus kundoo", "Bright golden-yellow songbird with a black eye stripe and black wings."),
    "lesser_flamingo": ("Phoeniconaias minor", "Smaller, deeper-pink flamingo with a dark crimson-black bill."),
    "mallard": ("Anas platyrhynchos", "Widespread dabbling duck; breeding males have a glossy green head and yellow bill."),
    "montagus_harrier": ("Circus pygargus", "Slender migratory harrier; males have gray plumage with black wingtips and dark wing bars."),
    "pallid_harrier": ("Circus macrourus", "Pale, narrow-winged harrier; males are ghostly gray-white with black wing wedges."),
    "pied_kingfisher_ceryle_rudis": ("Ceryle rudis", "Black-and-white speckled kingfisher famous for hovering above water before diving."),
    "sarus_crane_tallest_flying_bird": ("Antigone antigone", "Tallest flying bird in the world, gray body with a distinctive bare red head and upper neck."),
    "shikra_tachyspiza_badia": ("Tachyspiza badia", "Small woodland accipiter hawk with pale barred underparts and red/orange eyes."),
    "short_toed_snake_eagle": ("Circaetus gallicus", "Medium-large eagle specialized for hunting snakes, with broad wings and pale barred belly."),
    "steppe_eagle": ("Aquila nipalensis", "Large migratory brown eagle with a prominent yellow gape extending past the eye."),
    "white_eyed_buzzard": ("Butastur teesa", "Small open-country raptor with pale/white iris, dark throat stripe, and rufous tail."),
    "white_throated_kingfisher": ("Halcyon smyrnensis", "Tree kingfisher with bright blue back/wings, chocolate-brown head, and white throat."),
}


@st.cache_resource
def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@st.cache_resource
def get_class_names() -> list[str]:
    return load_class_names("outputs/class_names.json")


@st.cache_resource
def get_model(model_key: str, num_classes: int):
    return load_model(model_key, num_classes, get_device())


def main():
    st.title("Artimis Bird Species Classifier")
    st.caption("20-Class Indian Bird Species Recognition — PyTorch CNN, Transfer Learning & Fine-Tuning")

    device = get_device()
    try:
        class_names = get_class_names()
    except FileNotFoundError as exc:
        st.error(str(exc))
        return

    with st.sidebar:
        st.header("Configuration")
        available_keys = [
            k for k, spec in MODEL_SPECS.items() if Path(spec["checkpoint"]).exists()
        ]
        if not available_keys:
            st.error("No saved model checkpoints found in `models/`. Run `bird_classification.ipynb` first.")
            return

        selected_key = st.selectbox(
            "Select Model",
            options=available_keys,
            format_func=lambda k: MODEL_SPECS[k]["label"],
        )
        top_k = st.slider("Top-K Predictions", min_value=3, max_value=min(10, len(class_names)), value=5)
        st.info(f"Inference device: **{device.type.upper()}**")

        comp_path = Path("outputs/model_comparison.csv")
        if comp_path.exists():
            st.subheader("Test Set Benchmarks")
            comp_df = pd.read_csv(comp_path)[["Model", "Test Accuracy", "Macro F1", "Size (MB)"]]
            st.dataframe(comp_df, hide_index=True, use_container_width=True)

    uploaded = st.file_uploader("Upload a bird image (JPG / PNG)", type=["jpg", "jpeg", "png"])
    if uploaded is None:
        st.info("Upload a bird photograph above to see the predicted species, confidence score, and top-k breakdown.")
        return

    image = Image.open(uploaded).convert("RGB")
    model = get_model(selected_key, len(class_names))
    _, predictions = predict_image(image, model, class_names, device, top_k=top_k)

    top_pred = predictions[0]
    col1, col2 = st.columns([1, 1.2], gap="large")

    with col1:
        st.image(image, caption="Uploaded Bird Image", use_container_width=True)

    with col2:
        st.subheader("Prediction Result")
        m1, m2 = st.columns(2)
        m1.metric("Predicted Species", top_pred["species"])
        m2.metric("Confidence", f"{top_pred['confidence'] * 100:.2f}%")

        raw_key = top_pred["raw_label"]
        if raw_key in SPECIES_INFO:
            sci_name, summary = SPECIES_INFO[raw_key]
            st.markdown(f"**Scientific Name:** *{sci_name}*  \n{summary}")

        st.markdown("#### Top-K Probability Breakdown")
        chart_df = pd.DataFrame({
            "Species": [p["species"] for p in predictions],
            "Confidence (%)": [round(p["confidence"] * 100, 2) for p in predictions],
        }).set_index("Species")
        st.bar_chart(chart_df, horizontal=True)
        st.dataframe(
            pd.DataFrame({
                "Rank": range(1, len(predictions) + 1),
                "Species": [p["species"] for p in predictions],
                "Confidence (%)": [f"{p['confidence'] * 100:.2f}%" for p in predictions],
            }),
            hide_index=True,
            use_container_width=True,
        )


if __name__ == "__main__":
    main()
