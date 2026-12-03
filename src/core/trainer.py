import torch
from torch.utils.data import DataLoader
from src.core.losses import bce_logits_loss, AussieAutoDiffLoss

class Step1Trainer:
    def __init__(self, model, optimizer, device):
        self.model = model.to(device)
        self.optimizer = optimizer
        self.device = device

    def train_epoch(self, dataloader: DataLoader):
        self.model.train()
        total_loss = 0.0
        
        for batch_features, batch_labels, batch_weights in dataloader:
            batch_features = batch_features.to(self.device)
            batch_labels = batch_labels.to(self.device)
            batch_weights = batch_weights.to(self.device)
            
            self.optimizer.zero_grad()
            
            # Predict raw logits
            logits = self.model(batch_features)
            loss = bce_logits_loss(logits, batch_labels, weights=batch_weights)
            
            loss.backward()
            self.optimizer.step()
            
            total_loss += loss.item()
            
        return total_loss / len(dataloader)


class Step2AussieTrainer:
    def __init__(self, classifier_model, unfolder_model, optimizer, device):
        """
        classifier_model: Pre-trained Step 1 DNN (Will be structurally frozen).
        unfolder_model: Small MLP mapping invariant mass -> Moments.
        """
        self.classifier = classifier_model.to(device)
        self.unfolder = unfolder_model.to(device)
        self.optimizer = optimizer
        self.device = device
        self.loss_fn = AussieAutoDiffLoss()
        
        # Explicitly freeze classifier to prevent the optimizer from touching it,
        # but ensure requires_grad=True is active so autograd can calculate Jacobians.
        for param in self.classifier.parameters():
            param.requires_grad = True

    def train_epoch(self, dataloader: DataLoader):
        """
        Trains the Unfolder using the AUSSIE gradient matching technique.
        Expects a dataloader containing purely the SIMULATION (MC) events.
        """
        self.unfolder.train()
        self.classifier.eval() # Disable dropout/batchnorm in classifier
        
        total_gradnorm_loss = 0.0
        
        for batch_reco_features, batch_dependents, batch_jpac_bases, batch_weights in dataloader:
            batch_reco_features = batch_reco_features.to(self.device)
            batch_dependents = batch_dependents.to(self.device)
            batch_weights = batch_weights.to(self.device)
            
            # Move the dictionary of basis tensors to the GPU
            batch_jpac_bases = {k: v.to(self.device) for k, v in batch_jpac_bases.items()}
            
            self.optimizer.zero_grad()
            
            # 1. Evaluate frozen classifier to get Data/MC mismatch (Logits)
            with torch.enable_grad():
                logits_x = self.classifier(batch_reco_features)
            
            # 2. Mathematically construct the physical density ratio R_z
            # The network dynamically yields the density ratio and the moment dictionary
            r_z_unfolded, _ = self.unfolder(batch_dependents, batch_jpac_bases)
            
            # 3. Calculate the AutoDiff L1 Gradient Norm
            loss = self.loss_fn(self.classifier, logits_x, r_z_unfolded)
            
            # 4. Backpropagate the gradient norm loss strictly to the Unfolder parameters
            loss.backward()
            self.optimizer.step()
            
            total_gradnorm_loss += loss.item()
            
        return total_gradnorm_loss / len(dataloader)
