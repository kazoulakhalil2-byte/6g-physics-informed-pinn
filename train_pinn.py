import torch
import torch.optim as optim
import pandas as pd
import numpy as np
from torch.utils.data import DataLoader, TensorDataset
from models.pinn_model import PhysicsInformed6GModel, PhysicsGuidedLoss

print("🔮 Initializing 6G Physics-Informed Neural Network (PINN) Pipeline...")

# 1. Load Data
data_path = "/home/khalilkaz/Downloads/ns-allinone-3.47/ns-3.47/DlMacStats.txt"
df = pd.read_csv(data_path, sep='\t')

# Clean columns by stripping whitespace from headers
df.columns = df.columns.str.strip()

# 2. Physics Feature Engineering: Synthesize absolute distance from time matrix
# Formula: Distance = Initial Offset (e.g., 10m) + (Velocity * Time)
velocity_mps = 45.0  # 45 m/s based on your vehicle velocity configuration
df['distance'] = 10.0 + (velocity_mps * df['% time'])

# Select input features and targets
# Features: time, frame, sframe, sizeTb1, distance
X_raw = df[['% time', 'frame', 'sframe', 'sizeTb1', 'distance']].values
y_raw = df['mcsTb1'].values.reshape(-1, 1)

# Normalize features to prevent gradient explosions in neural layers
X_mean, X_std = X_raw.mean(axis=0), X_raw.std(axis=0)
y_mean, y_std = y_raw.mean(), y_raw.std()

# Ensure we don't divide by zero if std is somehow 0
X_std[X_std == 0] = 1.0

X_scaled = (X_raw - X_mean) / X_std
y_scaled = (y_raw - y_mean) / y_std

# Convert to PyTorch Tensors (Float32)
X_tensor = torch.tensor(X_scaled, dtype=torch.float32)
y_tensor = torch.tensor(y_scaled, dtype=torch.float32)

# Create DataLoader
dataset = TensorDataset(X_tensor, y_tensor)
dataloader = DataLoader(dataset, batch_size=256, shuffle=True)

# 3. Instantiate Network & Physics Loss
# Find the exact feature index for distance inside our tensors
distance_feature_idx = 4  # Column index 4 matches 'distance' in our subset array

model = PhysicsInformed6GModel(input_dim=X_tensor.shape[1])
criterion = PhysicsGuidedLoss(distance_feature_idx=distance_feature_idx, physics_weight=0.5)
optimizer = optim.Adam(model.parameters(), lr=0.005)

# 4. Training Loop
print("🧠 Launching Physics-Guided Backpropagation over 15 Epochs...")
model.train()

for epoch in range(1, 16):
    epoch_total, epoch_data, epoch_phys = 0.0, 0.0, 0.0
    
    for batch_X, batch_y in dataloader:
        batch_X.requires_grad_(True)
        optimizer.zero_grad()
        
        # Forward pass
        predictions = model(batch_X)
        
        # Compute joint physics + data loss
        loss, data_loss, phys_loss = criterion(batch_X, predictions, batch_y)
        
        # Backward pass
        loss.backward()
        optimizer.step()
        
        epoch_total += loss.item()
        epoch_data += data_loss.item()
        epoch_phys += phys_loss.item()
        
    print(f"Epoch {epoch:02d}/15 | Total Loss: {epoch_total/len(dataloader):.4f} | Data Error (MSE): {epoch_data/len(dataloader):.4f} | Physics Penalty: {epoch_phys/len(dataloader):.4f}")

print("\n✅ PINN Training Complete! Model parameter optimization respects 6G channel mechanics.")
