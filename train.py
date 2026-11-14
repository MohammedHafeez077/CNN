from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "digits_dataset.csv"
MODEL_DIR = ROOT / "models"
MODEL_DIR.mkdir(exist_ok=True)
torch.manual_seed(42)
np.random.seed(42)

class DigitCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2)
        )
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(32 * 2 * 2, 64), nn.ReLU(),
            nn.Dropout(0.25), nn.Linear(64, 10)
        )
    def forward(self, x):
        return self.classifier(self.features(x))

if not DATA_PATH.exists():
    raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")
df = pd.read_csv(DATA_PATH)
X = df.drop(columns=["label"]).to_numpy(dtype=np.float32).reshape(-1, 1, 8, 8) / 16.0
y = df["label"].to_numpy(dtype=np.int64)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
train_loader = DataLoader(
    TensorDataset(torch.tensor(X_train), torch.tensor(y_train)),
    batch_size=64, shuffle=True
)
model = DigitCNN()
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
EPOCHS = 35
for epoch in range(EPOCHS):
    model.train()
    total_loss = 0.0
    for images, labels in train_loader:
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    print(f"Epoch {epoch+1:02d}/{EPOCHS} - loss: {total_loss/len(train_loader):.4f}")

model.eval()
with torch.no_grad():
    outputs = model(torch.tensor(X_test))
    predictions = outputs.argmax(dim=1).numpy()
metrics = {
    "accuracy": float(accuracy_score(y_test, predictions)),
    "precision_macro": float(precision_score(y_test, predictions, average="macro", zero_division=0)),
    "recall_macro": float(recall_score(y_test, predictions, average="macro", zero_division=0)),
    "f1_macro": float(f1_score(y_test, predictions, average="macro", zero_division=0)),
    "train_rows": int(len(y_train)),
    "test_rows": int(len(y_test)),
    "epochs": EPOCHS
}
torch.save({"model_state_dict": model.state_dict(), "metrics": metrics}, MODEL_DIR / "digit_cnn.pth")
with open(MODEL_DIR / "metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)
print("\\nTraining complete. Evaluation:")
print(json.dumps(metrics, indent=2))
