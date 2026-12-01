"""Reusable inference module and CLI for Artimis Bird Species Classifier."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

EVAL_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])

MODEL_SPECS = {
    "efficientnet_b0_ft": {
        "label": "EfficientNet-B0 (Fine-Tuned)",
        "checkpoint": "models/best_efficientnet_b0_ft.pth",
    },
    "resnet18_ft": {
        "label": "ResNet-18 (Fine-Tuned)",
        "checkpoint": "models/best_resnet18_ft.pth",
    },
    "resnet18_tl": {
        "label": "ResNet-18 (Frozen TL)",
        "checkpoint": "models/best_resnet18_tl.pth",
    },
    "custom_cnn": {
        "label": "Custom CNN (From Scratch)",
        "checkpoint": "models/best_custom_cnn.pth",
    },
}


class CustomCNN(nn.Module):
    """4-block double-conv CNN built from scratch using nn.Sequential."""

    def __init__(self, num_classes: int):
        super().__init__()
        self.features = nn.Sequential(
            # Block 1: 3 -> 32 (224x224 -> 112x112)
            nn.Conv2d(3, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),

            # Block 2: 32 -> 64 (112x112 -> 56x56)
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),

            # Block 3: 64 -> 128 (56x56 -> 28x28)
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Dropout2d(0.10),

            # Block 4: 128 -> 256 (28x28 -> 14x14)
            nn.Conv2d(128, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Dropout2d(0.15),
        )
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Dropout(0.4),
            nn.Linear(256, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)


def format_species_name(raw_name: str) -> str:
    """Convert folder-style class names into readable title-case species names."""
    return raw_name.replace("-", " ").replace("_", " ").title()


def load_class_names(path: str | Path = "outputs/class_names.json") -> list[str]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Class names file not found at '{path}'. Run bird_classification.ipynb first."
        )
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def build_model(model_key: str, num_classes: int) -> nn.Module:
    if model_key == "custom_cnn":
        return CustomCNN(num_classes)
    if model_key in ("resnet18_tl", "resnet18_ft"):
        model = models.resnet18(weights=None)
        model.fc = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(model.fc.in_features, num_classes),
        )
        return model
    if model_key == "efficientnet_b0_ft":
        model = models.efficientnet_b0(weights=None)
        model.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(model.classifier[1].in_features, num_classes),
        )
        return model
    raise ValueError(f"Unknown model key '{model_key}'. Choose from {list(MODEL_SPECS.keys())}")


def load_model(
    model_key: str,
    num_classes: int,
    device: torch.device,
    checkpoint_path: str | Path | None = None,
) -> nn.Module:
    if model_key not in MODEL_SPECS:
        raise ValueError(f"Unknown model key '{model_key}'. Choose from {list(MODEL_SPECS.keys())}")
    ckpt = Path(checkpoint_path or MODEL_SPECS[model_key]["checkpoint"])
    if not ckpt.exists():
        raise FileNotFoundError(
            f"Checkpoint not found at '{ckpt}'. Run bird_classification.ipynb to train and save models."
        )
    model = build_model(model_key, num_classes)
    state_dict = torch.load(ckpt, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model


def predict_image(
    image_input: str | Path | Image.Image,
    model: nn.Module,
    class_names: list[str],
    device: torch.device,
    top_k: int = 5,
) -> tuple[Image.Image, list[dict]]:
    """Run top-k species prediction on a file path or PIL Image."""
    if isinstance(image_input, (str, Path)):
        img_path = Path(image_input)
        if not img_path.exists():
            raise FileNotFoundError(f"Input image not found: {img_path}")
        img = Image.open(img_path).convert("RGB")
    elif isinstance(image_input, Image.Image):
        img = image_input.convert("RGB")
    else:
        raise TypeError("image_input must be a file path or PIL.Image.Image")

    tensor = EVAL_TRANSFORM(img).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1).squeeze(0)

    k = min(top_k, len(class_names))
    top_probs, top_indices = torch.topk(probs, k=k)
    results = [
        {
            "raw_label": class_names[idx.item()],
            "species": format_species_name(class_names[idx.item()]),
            "confidence": float(prob.item()),
        }
        for prob, idx in zip(top_probs, top_indices)
    ]
    return img, results


def save_prediction_plot(img: Image.Image, results: list[dict], output_path: str | Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    ax1.imshow(img)
    ax1.set_title(
        f"Prediction: {results[0]['species']}\nConfidence: {results[0]['confidence'] * 100:.2f}%",
        fontweight="bold",
    )
    ax1.axis("off")

    labels = [r["species"] for r in reversed(results)]
    scores = [r["confidence"] * 100 for r in reversed(results)]
    ax2.barh(labels, scores, color="#2b6cb0")
    ax2.set_xlim(0, 105)
    ax2.set_xlabel("Confidence (%)")
    ax2.set_title("Top-K Predictions", fontweight="bold")
    for idx, score in enumerate(scores):
        ax2.text(score + 1.5, idx, f"{score:.1f}%", va="center", fontsize=9)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Predict bird species from an image.")
    parser.add_argument("--image", required=True, help="Path to input bird image.")
    parser.add_argument(
        "--model",
        default="efficientnet_b0_ft",
        choices=list(MODEL_SPECS.keys()),
        help="Model checkpoint to use for inference.",
    )
    parser.add_argument("--top-k", type=int, default=5, help="Number of top predictions to display.")
    parser.add_argument("--save-plot", default=None, help="Optional path to save prediction visual.")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    class_names = load_class_names()
    model = load_model(args.model, len(class_names), device)
    img, preds = predict_image(args.image, model, class_names, device, top_k=args.top_k)

    print(f"\nModel: {MODEL_SPECS[args.model]['label']} ({device})")
    print(f"Image: {args.image}")
    print("-" * 50)
    for rank, item in enumerate(preds, start=1):
        print(f"{rank}. {item['species']:<35} {item['confidence'] * 100:6.2f}%")

    if args.save_plot:
        save_prediction_plot(img, preds, args.save_plot)
        print(f"\nSaved prediction visualization to: {args.save_plot}")


if __name__ == "__main__":
    main()
