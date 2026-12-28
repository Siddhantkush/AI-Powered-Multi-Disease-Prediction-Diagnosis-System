import sys
import subprocess
from pathlib import Path
from PIL import Image


def install_packages(packages):
    print(f"Installing missing packages: {', '.join(packages)}")
    subprocess.check_call([sys.executable, "-m", "pip", "install", *packages])


def import_torch():
    try:
        import torch
        import torchvision
    except ModuleNotFoundError as exc:
        missing_pkg = exc.name or str(exc).strip().strip("'")
        print(f"Package '{missing_pkg}' not found. Installing required dependencies...")
        install_packages(["torch==2.13.0", "torchvision==0.28.0"])
        import torch
        import torchvision
    return torch, torchvision


torch, torchvision = import_torch()
from torchvision import transforms
from xray_classifier import SimpleXRayCNN

# Must match the order used during training (ImageFolder class indices)
CLASS_NAMES = ["COVID", "NORMAL", "PNEUMONIA"]

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

SCRIPT_DIR = Path(__file__).resolve().parent


def resolve_path(path_str: str) -> Path:
    path = Path(path_str)
    if path.is_absolute():
        return path

    candidates = [
        SCRIPT_DIR.parent / path,
        Path.cwd() / path,
        SCRIPT_DIR.parent.parent / path,
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


def predict_image(image_path, model_path="models/xray_classifier.pth"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SimpleXRayCNN(num_classes=len(CLASS_NAMES))
    model_path = resolve_path(model_path)
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model checkpoint not found: {model_path}\n"
            "Train the X-ray classifier first by running:\n"
            "  python DISEASE_PREDICATION/src/xray_classifier.py"
        )
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()

    image_path = resolve_path(image_path)
    if not image_path.exists():
        raise FileNotFoundError(f"Input image not found: {image_path}")

    img = Image.open(image_path).convert("RGB")
    x = transform(img).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(x)
        probs = torch.softmax(outputs, dim=1)[0]  # shape: (num_classes,)

    # Build sorted list of predictions
    results = sorted(
        [{"class": CLASS_NAMES[i], "confidence": round(float(p) * 100, 2)}
         for i, p in enumerate(probs)],
        key=lambda r: r["confidence"],
        reverse=True
    )
    return results

def train_checkpoint_if_missing(model_path: Path, epochs: int = 1):
    if model_path.exists():
        return
    print(f"Model checkpoint not found at {model_path}. Training a new checkpoint now...")
    from xray_classifier import ChestXRayClassifier

    trainer = ChestXRayClassifier()
    trainer.train(epochs=epochs)

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model checkpoint was not created: {model_path}\n"
            "Please verify the chest X-ray dataset exists under DISEASE_PREDICATION/data/raw/chest_xray."
        )


if __name__ == "__main__":
    # Example prediction on a test image from the PNEUMONIA class
    test_image = "data/raw/chest_xray/test/PNEUMONIA/pneumonia_027.png"
    model_path = resolve_path("models/xray_classifier.pth")
    train_checkpoint_if_missing(model_path, epochs=1)
    predictions = predict_image(test_image)

    print(f"Image: {resolve_path(test_image)}\n")
    print("Predictions:")
    for p in predictions:
        print(f"  {p['class']}: {p['confidence']}%")