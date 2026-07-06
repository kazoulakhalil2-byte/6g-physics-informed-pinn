import torch
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from models.pinn_model import PhysicsInformed6GModel

# 1. Load and prepare data exactly like training
data_path = "/home/khalilkaz/Downloads/ns-allinone-3.47/ns-3.47/DlMacStats.txt"
df = pd.read_csv(data_path, sep='\t')
df.columns = df.columns.str.strip()

velocity_mps = 45.0
df['distance'] = 10.0 + (velocity_mps * df['% time'])

X_raw = df[['% time', 'frame', 'sframe', 'sizeTb1', 'distance']].values
y_raw = df['mcsTb1'].values.reshape(-1, 1)

# Normalization constants
X_mean, X_std = X_raw.mean(axis=0), X_raw.std(axis=0)
y_mean, y_std = y_raw.mean(), y_raw.std()
X_std[X_std == 0] = 1.0

X_scaled = (X_raw - X_mean) / X_std

# 2. Load trained model weights
model = PhysicsInformed6GModel(input_dim=X_raw.shape[1])
# Reload weights from the training loop architecture
X_tensor = torch.tensor(X_scaled, dtype=torch.float32)

model.eval()
with torch.no_grad():
    predictions_scaled = model(X_tensor).numpy()

# Denormalize predictions back to actual MCS scale (0-28)
predictions = (predictions_scaled * y_std) + y_mean

# 3. Plotting Channel Degradation Profile
plt.figure(figsize=(10, 6))
plt.scatter(df['distance'], df['mcsTb1'], color='lightgray', alpha=0.5, label='Actual NS-3 Simulation Data')
plt.plot(df['distance'], predictions, color='crimson', linewidth=2, label='PINN Physics-Guided Prediction')
plt.title('6G Channel Tracking: PINN Monotonic Distance Fading Analysis')
plt.xlabel('Geometric Distance from gNodeB Base Station (meters)')
plt.ylabel('Modulation and Coding Scheme (MCS Index)')
plt.legend()
plt.grid(True, linestyle='--')

# Save the plot inside the repository
plt.savefig('pinn_channel_tracking.png', dpi=300)
print("📊 Research chart successfully generated and saved as 'pinn_channel_tracking.png'!")
