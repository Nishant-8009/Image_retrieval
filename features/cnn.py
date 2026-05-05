import torch
import torch.nn as nn
import torch.nn.functional as F


class CNNModel(nn.Module):
    def __init__(self, inchannels=3, embed_dim=256, num_classes=10):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(inchannels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.AdaptiveAvgPool2d((4, 4))
        )

        self.flatten = nn.Flatten()

        self.fc = nn.Sequential(
            nn.Linear(128 * 4 * 4, 512),
            nn.ReLU(),
            nn.Dropout(0.3)
        )

        self.embedding = nn.Linear(512, embed_dim)
        self.classifier = nn.Linear(512, num_classes)

    def forward(self, x):
        x = self.features(x)
        x = self.flatten(x)
        h = self.fc(x)

        features = self.embedding(h)
        features = F.normalize(features, p=2, dim=1)  # IMPORTANT

        logits = self.classifier(h)

        return logits, features


class CNNFeatureExtractor:
    def __init__(self, model, device='cpu'):
        self.model = model.to(device)
        self.model.eval()
        self.device = device

    def extract(self, image):
        with torch.no_grad():
            if image.dim() == 3:
                image = image.unsqueeze(0)

            image = image.to(self.device)

            _, features = self.model(image)

            return features.cpu().numpy().flatten()
        
    def extractBatch(self, image):
        with torch.no_grad():
            if image.dim() == 3:
                image = image.unsqueeze(0)

            image = image.to(self.device)

            _, features = self.model(image)

            return features.cpu().numpy()