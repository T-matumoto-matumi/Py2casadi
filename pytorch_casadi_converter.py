
import torch
import torch.nn as nn
import casadi as ca
import numpy as np

class TorchToCasadi:
    """
    Converts a PyTorch model to a CasADi expression.
    Supports nn.Sequential, nn.Linear, and various activation functions.
    """
    def __init__(self, model):
        self.model = model
        self.model.eval() # Ensure model is in evaluation mode

    def predict(self, x_in):
        """
        Converts the PyTorch model forward pass to CasADi operations.
        
        Args:
            x_in: CasADi symbolic variable (SX or MX) or DM representing the input. 
                  Expected shape depends on the model's first layer logic.
                  For a simple MLP with Linear layers, shape should usually be (In_Features, 1).
        
        Returns:
            The CasADi expression representing the model output.
        """
        return self._convert_layer(self.model, x_in)

    def _convert_layer(self, layer, x):
        """
        Recursively handles layers.
        """
        # Handle Container Layers
        if isinstance(layer, nn.Sequential):
            for sub_layer in layer:
                x = self._convert_layer(sub_layer, x)
            return x

        # Handle Linear Layers
        elif isinstance(layer, nn.Linear):
            return self._convert_linear(layer, x)

        # Handle Activation Functions
        elif isinstance(layer, nn.ReLU):
            return ca.fmax(0.0, x)
        elif isinstance(layer, nn.Tanh):
            return ca.tanh(x)
        elif isinstance(layer, nn.Sigmoid):
            return 1.0 / (1.0 + ca.exp(-x))
        elif isinstance(layer, nn.LeakyReLU):
            # LeakyReLU: max(0, x) + negative_slope * min(0, x)
            return ca.fmax(0.0, x) + layer.negative_slope * ca.fmin(0.0, x)
        elif isinstance(layer, nn.ELU):
            # ELU: x if x > 0 else alpha * (exp(x) - 1)
            # CasADi: fmax(0, x) + alpha * (exp(fmin(0, x)) - 1)
            return ca.fmax(0.0, x) + layer.alpha * (ca.exp(ca.fmin(0.0, x)) - 1.0)
        elif isinstance(layer, nn.Softplus):
            # Softplus: 1/beta * log(1 + exp(beta * x))
            return (1.0 / layer.beta) * ca.log(1.0 + ca.exp(layer.beta * x))
        
        # Handle Output/Utility Layers
        elif isinstance(layer, nn.Dropout):
            return x # Identity during inference
        elif isinstance(layer, nn.Flatten):
            # In CasADi, matrices are often already effectively 1D or 2D.
            # If we are maintaining (N, 1) column vectors, Flatten might just be identity 
            # or a reshape if the previous layer produced a 2D matrix structure.
            # For MLPs, x is usually (N, 1), so Flatten is usually a no-op or ensured by reshape logic.
            # We'll enforce a column vector reshape just in case if input is a matrix.
             # Get total elements
            if hasattr(x, 'numel'): # CasADi object
                numel = x.numel()
                return x.reshape((numel, 1))
            return x

        # Recurse for other custom modules that might be composite
        # If it's a custom generic nn.Module without children and not handled above, we can't do much.
        elif list(layer.children()):
            for sub_layer in layer.children():
                x = self._convert_layer(sub_layer, x)
            return x
        
        else:
            raise NotImplementedError(f"Layer type {type(layer)} is not supported yet.")

    def _convert_linear(self, layer, x):
        # Extract weights and bias
        # PyTorch Linear weight: (Out, In)
        # PyTorch Linear bias: (Out,)
        W = layer.weight.detach().numpy().astype(np.float64)
        if layer.bias is not None:
            b = layer.bias.detach().numpy().reshape(-1, 1).astype(np.float64)
            b_ca = ca.DM(b)
        else:
            b_ca = 0.0

        W_ca = ca.DM(W)
        
        # Matrix Multiplication
        # W (Out, In) * x (In, 1) -> (Out, 1)
        # Verify x shape compatibility roughly? CasADi handles mismatch errors.
        return ca.mtimes(W_ca, x) + b_ca
