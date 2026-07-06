import torch
import torch.nn as nn

class PhysicsInformed6GModel(nn.Module):
    def __init__(self, input_dim):
        super(PhysicsInformed6GModel, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.SiLU(),  # SiLU allows smooth derivative calculations for physics gradients
            nn.Linear(64, 32),
            nn.SiLU(),
            nn.Linear(32, 1)  # Outputs predicted MCS value directly
        )
        
    def forward(self, x):
        return self.network(x)

class PhysicsGuidedLoss(nn.Module):
    def __init__(self, distance_feature_idx, physics_weight=0.5):
        super(PhysicsGuidedLoss, self).__init__()
        self.mse_loss = nn.MSELoss()
        self.distance_idx = distance_feature_idx
        self.physics_weight = physics_weight  # Controls how strictly physics rules are enforced

    def forward(self, inputs, predictions, targets):
        # 1. Standard Data Loss (Mean Squared Error)
        data_loss = self.mse_loss(predictions, targets)
        
        # 2. Physics-Informed Regularization (Monotonic Decreasing Constraint)
        # Compute auto-gradients (derivatives)
        gradients = torch.autograd.grad(
            outputs=predictions,
            inputs=inputs,
            grad_outputs=torch.ones_like(predictions),
            create_graph=True,
            retain_graph=True,
            only_inputs=True,
            allow_unused=True  # Prevents crashing if certain batch features lack gradient history
        )[0]
        
        # If tracking is successful, extract the derivative relative to the 'Distance' column
        if gradients is not None:
            distance_gradients = gradients[:, self.distance_idx]
            # Physics rule: As distance increases, signal drops. Therefore, derivative MUST be negative.
            # If the derivative is positive (> 0), it violates wave mechanics. We capture and penalize it.
            physics_violations = torch.clamp(distance_gradients, min=0.0)
            physics_loss = torch.mean(physics_violations ** 2)
        else:
            physics_loss = torch.tensor(0.0, device=predictions.device)
        
        # Total Joint Loss
        total_loss = data_loss + (self.physics_weight * physics_loss)
        return total_loss, data_loss, physics_loss
