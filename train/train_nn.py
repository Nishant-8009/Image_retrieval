import os
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from utils import get_dataset
from features.neural import SimpleNN
from torch.utils.data import random_split, DataLoader

MODEL_DIR = "models"

def ensure_model_dir():
    if not os.path.exists(MODEL_DIR):
        os.makedirs(MODEL_DIR)
      
def get_dataset_config(dataset_name):
    dataset_name = dataset_name.lower()

    if dataset_name == "mnist":
        return {
            "inchannels": 1,
            "img_size": 28
        }
    elif dataset_name == "cifar10":
        return {
            "inchannels": 3,
            "img_size": 32
        }
    elif dataset_name == "stl10":
        return {
            "inchannels": 3,
            "img_size": 96
        }
    else:
        raise ValueError(f"Unsupported dataset: {dataset_name}")
  
def train_model(model, train_loader, val_loader,
                max_epochs=60, patience=10, lr=5e-4, device='cpu', dataset_name="cifar10"):

    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=2
    )

    best_loss = float('inf')
    patience_counter = 0

    for epoch in range(max_epochs):

        # ---- Training ----
        model.train()
        train_loss = 0
        correct = 0
        total = 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()

            outputs, embeddings = model(images)

            loss = criterion(outputs, labels)
            loss.backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

            optimizer.step()

            train_loss += loss.item()
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

        train_loss /= len(train_loader)
        train_acc = correct / total

        # ---- Validation ----
        model.eval()
        val_loss = 0
        correct = 0
        total = 0

        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)

                outputs, embeddings = model(images)
                embeddings = embeddings / (embeddings.norm(dim=1, keepdim=True) + 1e-8)

                loss = criterion(outputs, labels)

                val_loss += loss.item()
                preds = outputs.argmax(dim=1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)

        val_loss /= len(val_loader)
        val_acc = correct / total

        print(f"Epoch {epoch+1} | "
              f"Train Loss: {train_loss:.4f}, Acc: {train_acc:.4f} | "
              f"Val Loss: {val_loss:.4f}, Acc: {val_acc:.4f}")


        scheduler.step(val_loss)

        # ---- Early Stopping ----
        if val_loss < best_loss:
            best_loss = val_loss
            patience_counter = 0
            ensure_model_dir()
            model_name = f"best_nn_{dataset_name}.pth"
            torch.save(model.state_dict(), os.path.join(MODEL_DIR,model_name))
        else:
            patience_counter += 1

        if patience_counter >= patience:
            print("Early stopping triggered")
            break

    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="cifar10",
                        help="Dataset name: mnist | cifar10 | stl10")
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=60)

    args = parser.parse_args()

    dataset_name = args.dataset.lower()
    batch_size = args.batch_size
    max_epochs = args.epochs
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"[INFO] Dataset: {dataset_name}")
    print(f"[INFO] Device: {device}")
    train_dataset, _ = get_dataset(dataset_name, split='train')

    train_size = int(0.9 * len(train_dataset))
    val_size = len(train_dataset) - train_size

    train_subset, val_subset = random_split(train_dataset, [train_size, val_size])

    train_loader = DataLoader(train_subset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_subset, batch_size=batch_size, shuffle=False)
    config = get_dataset_config(dataset_name)
    inchannels = config["inchannels"]
    img_size = config["img_size"]

    nn_model = SimpleNN(input_dim=inchannels*img_size*img_size)
    train_model(nn_model, train_loader, val_loader,max_epochs=max_epochs, device=device, dataset_name=dataset_name)