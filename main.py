import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader, random_split
from sklearn.metrics import accuracy_score
import pandas as pd
import numpy as np
import os

import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

dataset_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dataset")
dataset_train_file = "train.csv"
dataset_test_file = "test.csv"
train_path = os.path.join(dataset_dir, dataset_train_file)
test_path = os.path.join(dataset_dir, dataset_test_file)

print(f"train: {train_path}, test: {test_path}")

class dataset_csv(Dataset):
    def __init__(self, csv_file, train=True):
        super().__init__()
        self.data = pd.read_csv(csv_file, header=None)
        self.features = list()
        self.labels = list()
        for index in range(self.data.shape[0]):
            if train == True:
                self.currentFeatures = list(map(int, (str(self.data.iloc[index,:].values[0]).split()[1:])))
                self.currentLabels = list([int(str(self.data.iloc[index,:].values[0]).split()[0])])
                self.features.append(self.currentFeatures)
                self.labels.append(self.currentLabels)
            else:
                self.currentFeatures = list(map(int, (str(self.data.iloc[index,:].values[0]).split()[:])))
                self.features.append(self.currentFeatures)
                self.labels.append(0)
        self.class_num = len(np.unique(self.labels))
        self.input_size = len(self.features[0])
        self.features = torch.tensor(self.features, dtype=torch.float32)
        self.labels = torch.tensor(self.labels, dtype=torch.long)
    def __len__(self):
        return len(self.data)
    def __getitem__(self, idx):
        return self.features[idx], self.labels[idx]

full_dataset = dataset_csv(train_path)
test_set = dataset_csv(test_path, train=False)

train_size = int(0.8 * len(full_dataset))
val_size = len(full_dataset) - train_size

train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
full_loader = DataLoader(full_dataset, batch_size=32, shuffle=True)
test_loader = DataLoader(test_set, batch_size=32, shuffle=False)

device = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else "cpu"
print(f"Using {device} device")

class NeuralNetwork(nn.Module):
    def __init__(self, input_size, num_class):
        super().__init__()
        self.linear_relu_stack = nn.Sequential(
            nn.Linear(input_size, 2048), nn.PReLU(),
            nn.BatchNorm1d(2048), nn.Dropout(0.2),
            nn.Linear(2048, 1024), nn.PReLU(),
            nn.BatchNorm1d(1024), nn.Dropout(0.2),
            nn.Linear(1024, 512), nn.PReLU(),
            nn.BatchNorm1d(512), nn.Dropout(0.2),
            nn.Linear(512, num_class), 
        )

    def forward(self, x):
        #x = self.flatten(x)
        logits = self.linear_relu_stack(x)
        return logits

model = NeuralNetwork(input_size=full_dataset.input_size, num_class=full_dataset.class_num+1).to(device)
print(model)

loss_func = nn.CrossEntropyLoss()
#optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-5)
optimizer = torch.optim.SGD(model.parameters(), lr=0.001, momentum=0.95, weight_decay=1e-5)
    
def train(dataloader, model, loss_fn, optimizer):
    size = len(dataloader.dataset)
    model.train()
    train_loss, correct = 0, 0
    for batch, (X, y) in enumerate(dataloader):
        X, y = X.to(device), y.to(device)
        y = y.squeeze()
        # Compute prediction error
        pred = model(X)
        loss = loss_fn(pred, y)

        # Backpropagation
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

        train_loss += loss_fn(pred, y).item()
        correct += (pred.argmax(1) == y).type(torch.float).sum().item()

        if batch % 1000 == 0:
            loss, current = loss.item(), (batch + 1) * len(X)
            print(f"loss: {loss:>7f}  [{current:>5d}/{size:>5d}]")
    train_loss /= len(dataloader)
    correct /= size
    print(f"Train Error: \n Accuracy: {(100*correct):>0.1f}%, Avg Train loss: {train_loss:>8f} \n")
    return train_loss, correct

def val(dataloader, model, loss_fn):
    size = len(dataloader.dataset)
    num_batches = len(dataloader)
    model.eval()
    test_loss, correct = 0, 0
    all_targets = []
    all_preds = []
    with torch.no_grad():
        for X, y in dataloader:
            X, y = X.to(device), y.to(device)
            y = y.squeeze()
            pred = model(X)
            test_loss += loss_fn(pred, y).item()
            correct += (pred.argmax(1) == y).type(torch.float).sum().item()
            all_targets.extend(y.cpu().numpy())
            all_preds.extend(pred.argmax(1).cpu().numpy())
    test_loss /= num_batches
    correct /= size
    print(f"Val Error: \n Accuracy: {(100*correct):>0.1f}%, Avg Val loss: {test_loss:>8f} \n")
    return test_loss, correct, all_targets, all_preds

def inference(dataloader, model, loss_fn):
    size = len(dataloader.dataset)
    num_batches = len(dataloader)
    it_id = 0
    data = list()
    model.eval()
    with torch.no_grad():
        for batch, (X, y) in enumerate(dataloader):
            X = X.to(device)
            pred = model(X)
            for i in range(len((pred.argmax(1)).type(torch.int))):
                result = {"ID": i + it_id, "Target": (pred.argmax(1)).type(torch.int)[i].item()}
                data.append(result)
            it_id += 32
    df = pd.DataFrame(data)
    df.to_csv("submission.csv", index=False)

def plot_training_history(train_acc, val_acc, train_loss, val_loss):
    epochs_range = range(1, len(train_acc) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    ax1.plot(epochs_range, train_acc, 'b-', label='Training Accuracy')
    ax1.plot(epochs_range, val_acc, 'r-', label='Validation Accuracy')
    ax1.set_title('Training and Validation Accuracy')
    ax1.set_xlabel('Epochs')
    ax1.set_ylabel('Accuracy')
    ax1.legend()
    ax1.grid(True, linestyle='--', alpha=0.7)
    
    ax2.plot(epochs_range, train_loss, 'b-', label='Training Loss')
    ax2.plot(epochs_range, val_loss, 'r-', label='Validation Loss')
    ax2.set_title('Training and Validation Loss')
    ax2.set_xlabel('Epochs')
    ax2.set_ylabel('Loss')
    ax2.legend()
    ax2.grid(True, linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig("history.png", dpi=300) # dpi=300 ensures high quality
    print(f"Training history plot saved to: history.png")
    plt.show()

def plot_confusion_matrix(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title('Validation Confusion Matrix')
    plt.ylabel('Actual Label')
    plt.xlabel('Predicted Label')
    plt.savefig("conf_matrix.png", dpi=300)
    print(f"Confusion matrix saved to: conf_matrix.png")
    plt.show()

epochs = 200

# Lists to track history
history_train_loss, history_train_acc = [], []
history_val_loss, history_val_acc = [], []

# Variables to hold the final epoch's predictions
final_val_targets, final_val_preds = [], []

for t in range(epochs):
    print(f"Epoch {t+1}\n-------------------------------")
    t_loss, t_acc = train(train_loader, model, loss_func, optimizer)
    v_loss, v_acc, v_targets, v_preds = val(val_loader, model, loss_func)
    
    # Save metrics
    history_train_loss.append(t_loss)
    history_train_acc.append(t_acc)
    history_val_loss.append(v_loss)
    history_val_acc.append(v_acc)
    
    # Update final predictions
    final_val_targets = v_targets
    final_val_preds = v_preds

print("Training Done!")

# --- 1. Plot History ---
plot_training_history(history_train_acc, history_val_acc, history_train_loss, history_val_loss)

# --- 2. Plot Confusion Matrix ---
plot_confusion_matrix(final_val_targets, final_val_preds)

# --- 3. Calculate F1 Score ---
# Using 'weighted' average handles multiclass imbalances well. 
f1 = f1_score(final_val_targets, final_val_preds, average='weighted')
print(f"\nFinal Validation F1 Score (weighted): {f1:.4f}")

# --- Inference ---
print("Running inference on test set...")
inference(test_loader, model, loss_func)
print("submission.csv generated!")