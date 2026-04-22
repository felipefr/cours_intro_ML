#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Apr 22 13:55:39 2026

@author: frocha
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

# Generate data
N = 2000
x1 = torch.randn(N, 1)
x2 = torch.randn(N, 1)
y  = x1**3 + x2**2

X = torch.cat([x1, x2, y], dim=1)

# Dataset
dataset = TensorDataset(X)
loader = DataLoader(dataset, batch_size=64, shuffle=True)

# Autoencoder
class Autoencoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(3, 8),
            nn.Tanh(),
            nn.Linear(8, 2)   # latent = 2D
        )
        self.decoder = nn.Sequential(
            nn.Linear(2, 8),
            nn.Tanh(),
            nn.Linear(8, 3)
        )

    def forward(self, x):
        z = self.encoder(x)
        x_rec = self.decoder(z)
        return x_rec

model = Autoencoder()

criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.01)

# Training
for epoch in range(200):
    for (xb,) in loader:
        x_rec = model(xb)
        loss = criterion(x_rec, xb)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    if epoch % 50 == 0:
        print(f"Epoch {epoch}, Loss: {loss.item():.6f}")

# Inspect latent space
test = torch.tensor([[2.0, 3.0, 2.0**3 + 3.0**2]])
z = model.encoder(test)
xrec = model.decoder(z)

print("\nLatent representation:", z.detach().numpy())
print("\nReconstructed:", xrec.detach().numpy())