"""Tiny transfer learning example with ResNet18
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import models, transforms
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import numpy as np
from pathlib import Path

ROOT = Path(__file__).parent
OUT = ROOT / 'outputs'
OUT.mkdir(exist_ok=True)

class TinyColorDataset(Dataset):
    # create simple synthetic colored squares for two classes
    def __init__(self, size=64, n_per_class=20, transform=None):
        self.transform = transform
        self.samples = []
        for i in range(n_per_class):
            img = np.zeros((size,size,3), dtype=np.uint8)
            # class 0: red square
            img[:] = (200,30,30)
            self.samples.append((Image.fromarray(img), 0))
            img2 = np.zeros((size,size,3), dtype=np.uint8)
            # class 1: green square
            img2[:] = (30,200,30)
            self.samples.append((Image.fromarray(img2), 1))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img, label = self.samples[idx]
        if self.transform:
            img = self.transform(img)
        return img, label

def train():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    transform = transforms.Compose([
        transforms.Resize((64,64)),
        transforms.ToTensor(),
    ])

    ds = TinyColorDataset(transform=transform)
    dl = DataLoader(ds, batch_size=8, shuffle=True)

    model = models.resnet18(pretrained=True)
    # replace final layer
    model.fc = nn.Linear(model.fc.in_features, 2)
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    opt = optim.SGD(model.parameters(), lr=0.01)

    for epoch in range(3):
        model.train()
        running = 0.0
        for x,y in dl:
            x,y = x.to(device), y.to(device)
            opt.zero_grad()
            out = model(x)
            loss = criterion(out, y)
            loss.backward()
            opt.step()
            running += loss.item()
        print(f'Epoch {epoch+1}, loss={running/len(dl):.4f}')

    # quick eval
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for x,y in dl:
            x,y = x.to(device), y.to(device)
            out = model(x)
            preds = out.argmax(dim=1)
            correct += (preds==y).sum().item()
            total += y.size(0)
    acc = correct/total
    print('Train accuracy (tiny dataset):', acc)
    torch.save(model.state_dict(), str(OUT / 'resnet18_tiny.pth'))

if __name__=='__main__':
    train()
