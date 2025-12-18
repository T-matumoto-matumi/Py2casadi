
import sys
import os
import numpy as np
import torch
import casadi as ca
import unittest
from unittest.mock import MagicMock

# Mock agxPython to avoid import errors if running in standard Python
sys.modules["agxPython"] = MagicMock()

# Add current directory to path
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(current_dir)

from mpc_controller import MPCController

class TestPyTorchToCasadi(unittest.TestCase):
    def setUp(self):
        # Paths directly from hydraulics_NNMPC.py usage
        # Assuming we are running from python_sim directory
        base_dir = current_dir
        self.model_path = os.path.join(base_dir, r"models\128_128\best_model.pth")
        self.config_path = os.path.join(base_dir, r"models\128_128\agx_open_3600_128_128_shuffle.yaml")
        self.scaler_x_path = os.path.join(base_dir, r"models\128_128\feature_scaler.joblib")
        self.scaler_y_path = os.path.join(base_dir, r"models\128_128\target_scaler.joblib")

        print("Initializing MPCController...")
        self.controller = MPCController(
            self.model_path, 
            self.config_path, 
            self.scaler_x_path, 
            self.scaler_y_path
        )
        print("Model loaded.")

    def test_conversion_accuracy(self):
        """
        Compare output of PyTorch model and CasADi converted model.
        """
        model = self.controller.model
        
        # Determine input size from the first layer of the model
        first_layer = model.model[0]
        input_size = first_layer.in_features
        print(f"Model Input Size: {input_size}")

        # Create random input (Batch size 1 for validation)
        # Using double precision as the model is set to double in MPCController
        x_numpy = np.random.randn(input_size, 1).astype(np.float64)
        
        # 1. PyTorch Forward Pass
        # PyTorch model expects (Batch, In) usually, but let's check how it's used.
        # layers are Linear(In, Out). Input should be (Batch, In).
        x_torch = torch.from_numpy(x_numpy.T) # Shape (1, Input_Size)
        
        with torch.no_grad():
            y_torch = model.model(x_torch)
            y_torch_np = y_torch.numpy().T # Shape (Output_Size, 1)

        # 2. CasADi Forward Pass
        # pytorch_to_casadi_mlp expects (Input_Size, 1) CasADi expression
        x_casadi = ca.DM(x_numpy)
        y_casadi_sym = self.controller.pytorch_to_casadi_mlp(x_casadi)
        y_casadi_np = np.array(y_casadi_sym) # Evaluate DM to numpy

        print(f"PyTorch Output: \n{y_torch_np.flatten()}")
        print(f"CasADi Output:  \n{y_casadi_np.flatten()}")
        
        # 3. Compare
        # Allow small tolerance for floating point arithmetic differences
        # PyTorch might use float32 weights if not careful, but MPCController calls .double()
        
        diff = np.abs(y_torch_np - y_casadi_np)
        max_diff = np.max(diff)
        print(f"Max Difference: {max_diff}")

        np.testing.assert_allclose(y_torch_np, y_casadi_np, rtol=1e-6, atol=1e-6)
        print("Assertion Passed: Outputs match within tolerance.")

if __name__ == '__main__':
    unittest.main()
