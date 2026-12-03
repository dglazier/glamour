import torch
import torch.nn as nn
import torch.nn.functional as F

class AussieAutoDiffLoss(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, classifier_model, logits_x, r_z_unfolded):
        """
        Calculates the AUSSIE AutoDiff L1 gradient-matching loss.
        
        Args:
            classifier_model (nn.Module): The frozen Step 1 DNN.
            logits_x (torch.Tensor): Raw logits from the Step 1 classifier evaluated on data (N, 1).
            r_z_unfolded (torch.Tensor): The analytical density ratio predicted by the 
                                         Step 2 Unfolder (Moments * JPAC Basis) (N, 1).
        
        Returns:
            torch.Tensor: The L1 norm of the gradients.
        """
        # Ensure gradients can flow through the classifier's predictions
        # even though its weights are structurally frozen during Step 2.
        
        # 1. The Logit Trick for numerical stability (No logs or division needed!)
        # L_MLC = exp(logits) - R_unfold * logits
        loss_reg = (torch.exp(logits_x) - r_z_unfolded * logits_x).mean()

        # 2. Extract the trainable parameters of the frozen classifier
        cls_params = [p for p in classifier_model.parameters() if p.requires_grad]
        
        # 3. Compute gradients of the MLC loss w.r.t the classifier's parameters.
        # create_graph=True allows the optimizer to backpropagate THROUGH these gradients
        # to update the Unfolder's parameters (the moments).
        grads_x = torch.autograd.grad(
            outputs=loss_reg,
            inputs=cls_params,
            create_graph=True,
            retain_graph=True,
            allow_unused=True
        )

        # 4. Compute the L1 norm of all gradients
        loss_gradnorm = 0.0
        num_params = 0
        for g in grads_x:
            if g is not None:
                loss_gradnorm += g.abs().sum()
                num_params += g.numel()

        # Normalize by number of parameters to maintain a stable learning rate scale
        loss_gradnorm = (loss_gradnorm / num_params) * 1e3
        
        return loss_gradnorm

def bce_logits_loss(logits, labels, weights=None):
    """
    Standard binary cross-entropy using logits for numerical stability (Step 1).
    """
    loss = F.binary_cross_entropy_with_logits(logits, labels, weight=weights, reduction='none')
    return loss.mean()
