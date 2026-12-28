import os
import sys
import subprocess
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent


def install_packages(packages):
    print(f"Installing missing packages: {', '.join(packages)}")
    subprocess.check_call([sys.executable, "-m", "pip", "install", *packages])


def import_torch_components():
    try:
        import torch
        import torch.nn as nn
        import torch.optim as optim
        from torch.utils.data import DataLoader
        from torchvision import transforms, datasets
    except ModuleNotFoundError as exc:
        missing_pkg = exc.name or str(exc).strip().strip("'")
        print(f"Package '{missing_pkg}' not found. Installing required dependencies...")
        install_packages(["torch==2.13.0", "torchvision==0.28.0"])
        import torch
        import torch.nn as nn
        import torch.optim as optim
        from torch.utils.data import DataLoader
        from torchvision import transforms, datasets
    return torch, nn, optim, DataLoader, transforms, datasets


torch, nn, optim, DataLoader, transforms, datasets = import_torch_components()

class SimpleXRayCNN(nn.Module):
    """Small CNN for 224x224 3-channel images -> num_classes."""
    def __init__(self, num_classes=3):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(),
            nn.MaxPool2d(2),  # 112
            nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.MaxPool2d(2),  # 56
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.MaxPool2d(2),  # 28
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),  # 1x1
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)


class ChestXRayClassifier:
    """Wraps data loading, training, and evaluation for the X-ray CNN."""
    def __init__(self, data_root="data/raw/chest_xray", num_classes=3, batch_size=32):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.data_root = Path(data_root)
        if not self.data_root.is_absolute():
            self.data_root = PROJECT_ROOT / self.data_root
        self.num_classes = num_classes
        self.batch_size = batch_size

        # ImageNet normalization values (common for transfer learning)
        self.train_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(10),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225]),
        ])
        self.eval_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225]),
        ])

        self.model = SimpleXRayCNN(num_classes).to(self.device)
        print(f"Using device: {self.device}")

    def get_loaders(self):
        train_ds = datasets.ImageFolder(self.data_root / "train",
                                        transform=self.train_transform)

        val_path = self.data_root / "val"
        try:
            val_ds = datasets.ImageFolder(val_path, transform=self.eval_transform)
        except FileNotFoundError:
            val_ds = None

        if val_ds is None or len(val_ds) == 0:
            print("Warning: validation dataset is missing or empty. Using training data for validation.")
            val_ds = datasets.ImageFolder(self.data_root / "train",
                                          transform=self.eval_transform)

        test_path = self.data_root / "test"
        try:
            test_ds = datasets.ImageFolder(test_path, transform=self.eval_transform)
        except FileNotFoundError:
            print("Warning: test dataset is missing or empty. Using validation data for testing.")
            test_ds = val_ds

        self.class_names = train_ds.classes
        print(f"Classes: {self.class_names}")
        print(f"Train: {len(train_ds)} | Val: {len(val_ds)} | Test: {len(test_ds)}")

        train_loader = DataLoader(train_ds, batch_size=self.batch_size,
                                  shuffle=True, num_workers=2)
        val_loader = DataLoader(val_ds, batch_size=self.batch_size,
                                shuffle=False, num_workers=2)
        test_loader = DataLoader(test_ds, batch_size=self.batch_size,
                                 shuffle=False, num_workers=2)
        return train_loader, val_loader, test_loader

    def train_epoch(self, loader, optimizer, criterion):
        self.model.train()
        running_loss, correct, total = 0.0, 0, 0
        for images, labels in loader:
            images, labels = images.to(self.device), labels.to(self.device)
            optimizer.zero_grad()
            outputs = self.model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
        return running_loss / len(loader), correct / total

    def evaluate(self, loader, criterion):
        self.model.eval()
        running_loss, correct, total = 0.0, 0, 0
        all_preds, all_labels = [], []
        with torch.no_grad():
            for images, labels in loader:
                images, labels = images.to(self.device), labels.to(self.device)
                outputs = self.model(images)
                loss = criterion(outputs, labels)
                running_loss += loss.item()
                _, predicted = torch.max(outputs, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
                all_preds.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
        return running_loss / len(loader), correct / total, all_preds, all_labels

    def train(self, epochs=15):
        train_loader, val_loader, test_loader = self.get_loaders()
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.AdamW(self.model.parameters(), lr=1e-3, weight_decay=1e-4)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

        best_val_acc = 0.0
        history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}

        print("\n" + "=" * 60)
        print("CHEST X-RAY CLASSIFICATION TRAINING")
        print("=" * 60)

        for epoch in range(epochs):
            train_loss, train_acc = self.train_epoch(train_loader, optimizer, criterion)
            val_loss, val_acc, _, _ = self.evaluate(val_loader, criterion)
            scheduler.step()

            history["train_loss"].append(train_loss)
            history["val_loss"].append(val_loss)
            history["train_acc"].append(train_acc)
            history["val_acc"].append(val_acc)

            saved = ""
            if val_acc >= best_val_acc:
                best_val_acc = val_acc
                model_dir = PROJECT_ROOT / "models"
                model_dir.mkdir(parents=True, exist_ok=True)
                torch.save(self.model.state_dict(), model_dir / "xray_classifier.pth")
                saved = " (saved)"

            print(f"Epoch [{epoch+1:2d}/{epochs}] "
                  f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | "
                  f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f}{saved}")

        print(f"\nBest Validation Accuracy: {best_val_acc:.4f}")

        # Final test-set evaluation
        test_loss, test_acc, test_preds, test_labels = self.evaluate(test_loader, criterion)
        print(f"\nTest Accuracy: {test_acc:.4f}")
        return history, (test_preds, test_labels, self.class_names)


if __name__ == "__main__":
    clf = ChestXRayClassifier()
    history, test_results = clf.train(epochs=15)