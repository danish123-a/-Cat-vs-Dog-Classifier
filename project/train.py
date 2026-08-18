import random
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from model import CatDogCNN


ROOT_DIR = Path(__file__).resolve().parents[1]
TRAIN_DIR = ROOT_DIR / ".kaggle" / "cat-and-dog" / "training_set" / "training_set"
MODEL_PATH = Path(__file__).resolve().parent / "cat_dog_model.pth"


class CatDogDataset(Dataset):
    def __init__(self, samples):
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        image, label = self.samples[index]
        return torch.from_numpy(image).float(), torch.tensor(label, dtype=torch.long)


def load_samples(folder, class_label):
    samples = []

    for file_path in sorted(folder.iterdir()):
        if file_path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp"}:
            continue

        image = cv2.imread(str(file_path))
        if image is None:
            continue

        image = cv2.resize(image, (64, 64))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = image.astype(np.float32) / 255.0
        image = np.transpose(image, (2, 0, 1))
        samples.append((image, class_label))

    return samples


def main():
    cat_dir = TRAIN_DIR / "cats"
    dog_dir = TRAIN_DIR / "dogs"

    if not cat_dir.exists() or not dog_dir.exists():
        raise FileNotFoundError(f"Dataset not found at {TRAIN_DIR}")

    samples = []
    samples.extend(load_samples(cat_dir, 0))
    samples.extend(load_samples(dog_dir, 1))

    if len(samples) == 0:
        raise ValueError("No images were loaded from the dataset folder.")

    random.Random(42).shuffle(samples)
    split_index = int(len(samples) * 0.8)

    train_samples = samples[:split_index]
    valid_samples = samples[split_index:]

    train_loader = DataLoader(CatDogDataset(train_samples), batch_size=32, shuffle=True)
    valid_loader = DataLoader(CatDogDataset(valid_samples), batch_size=32, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CatDogCNN().to(device)
    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    best_valid_loss = float("inf")

    for epoch in range(8):
        model.train()
        epoch_loss = 0.0

        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item() * images.size(0)

        train_loss = epoch_loss / len(train_loader.dataset)

        model.eval()
        valid_loss = 0.0
        correct = 0
        total = 0

        with torch.no_grad():
            for images, labels in valid_loader:
                images = images.to(device)
                labels = labels.to(device)

                outputs = model(images)
                loss = criterion(outputs, labels)
                valid_loss += loss.item() * images.size(0)

                predictions = outputs.argmax(dim=1)
                correct += (predictions == labels).sum().item()
                total += labels.size(0)

        valid_loss = valid_loss / len(valid_loader.dataset)
        accuracy = correct / total

        print(f"Epoch {epoch + 1:02d} | train_loss={train_loss:.4f} | valid_loss={valid_loss:.4f} | accuracy={accuracy:.4f}")

        if valid_loss < best_valid_loss:
            best_valid_loss = valid_loss
            torch.save(model.state_dict(), MODEL_PATH)

    print(f"Model saved to: {MODEL_PATH}")


if __name__ == "__main__":
    main()
