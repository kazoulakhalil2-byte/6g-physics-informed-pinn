# 📡 6G-Physics-Informed-PINN: Monotonic Fading Channel Tracker

An implementation of a **Physics-Informed Neural Network (PINN)** designed to track and forecast down-link Channel Quality (MCS/RSSI) in high-mobility 6G vehicle-to-infrastructure (V2I) deployments ($v = 45\text{ m/s}$).

## 🧠 The 6G Core Concept
Purely data-driven deep learning models often yield unphysical artifacts (e.g., predicting increasing signal strengths over expansive distances due to local multi-path scattering noise). This framework implements a **Physics-Guided Optimization** paradigm. 

By calculating the automatic differentiation gradient of the network's output with respect to spatial geometric coordinates, the loss function actively penalizes non-physical channel trends:

$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{MSE}} + \lambda \cdot \max\left(0, \frac{\partial \text{MCS}}{\partial \text{distance}}\right)$$

This forces the network parameters to adhere to the fundamental electromagnetic boundaries governed by **Free Space Path Loss (FSPL)** and monotonic spatial decay.

## 📊 Core Performance & Convergence
* **Data Loss (MSE):** `0.0006` (Near-perfect convergence on NS-3 telemetry)
* **Physics Violation Penalty:** `0.0000` (Fully regularized optimization)

![PINN Channel Tracking](pinn_channel_tracking.png)

## 🛠️ Repository Architecture
* `/models/pinn_model.py`: PyTorch module featuring the autograd-driven `PhysicsGuidedLoss` regularizer.
* `train_pinn.py`: Telemetry parser constructing physical spatial distance parameters from discrete NS-3 simulation timestamps.
* `plot_pinn.py`: Evaluation and visualization engine generating localized RF fading profiles.

## 🚀 Impact for 2026 Next-G Systems
This approach reduces the dependency on ultra-dense measurement data campaigns by utilizing wave propagation physics as a regularizing prior—crucial for real-time Radio Intelligent Controller (RIC) xApp provisioning in modern O-RAN architectures.
