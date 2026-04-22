#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Apr 22 13:49:06 2026

@author: frocha
"""

import torch
import torch.nn as nn
import torch.optim as optim

# Generate training data



N = 1000
x = torch.randn(N, 2)  # (x1, x2)
y = x[:, 0]**3 + x[:, 1]**2
y = y.unsqueeze(1)  # shape (N, 1)

# Simple neural network
model = nn.Sequential(
    nn.Linear(2, 16),
    nn.Tanh(),
    nn.Linear(16, 16),
    nn.Tanh(),
    nn.Linear(16, 1)
)

# Loss and optimizer
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.01)

# Training loop
for epoch in range(1000):
    y_pred = model(x)
    loss = criterion(y_pred, y)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if epoch % 100 == 0:
        print(f"Epoch {epoch}, Loss: {loss.item():.6f}")

# Test
test = torch.tensor([[2.0, 3.0]])
pred = model(test)
true = 2.0**3 + 3.0**2

print(f"\nPrediction: {pred.item():.4f}, True: {true:.4f}")