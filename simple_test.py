
import unittest
import torch
import torch.nn as nn
import casadi as ca
import numpy as np
from pytorch_casadi_converter import TorchToCasadi

class TestSimpleConversion(unittest.TestCase):
    def setUp(self):
        # 再現性のためにシードを固定
        torch.manual_seed(42)
        np.random.seed(42)

    def _check_outputs(self, model, input_dim):
        """
        PyTorchモデルとCasADi変換後の出力が一致するか確認するヘルパー関数
        """
        model.eval()
        converter = TorchToCasadi(model)

        # ランダムな入力データを作成
        # CasADi側は (Input_Dim, 1) の列ベクトルを想定
        x_np = np.random.randn(input_dim, 1).astype(np.float32)
        
        # 1. PyTorchでの推論
        # PyTorchは通常 (Batch, Input_Dim) を受け取るため、転置してバッチ次元を追加
        x_torch = torch.from_numpy(x_np.T) 
        with torch.no_grad():
            y_torch = model(x_torch)
            y_torch_np = y_torch.detach().numpy().flatten()

        # 2. CasADiでの推論
        x_casadi = ca.SX.sym('x', input_dim, 1)
        y_casadi_expr = converter.predict(x_casadi)
        
        # CasADi関数を作成して数値を評価
        f = ca.Function('f', [x_casadi], [y_casadi_expr])
        y_casadi_val = np.array(f(x_np)).flatten()

        # 3. 比較
        # 浮動小数点の誤差を考慮して assert_allclose を使用
        print(f"Testing model: {model}")
        print(f"PyTorch output: {y_torch_np}")
        print(f"CasADi output:  {y_casadi_val}")
        np.testing.assert_allclose(y_torch_np, y_casadi_val, rtol=1e-5, atol=1e-5)
        print("OK!\n")

    def test_linear_layer(self):
        print("Running test_linear_layer...")
        # 単純な線形層: 3入力 -> 2出力
        model = nn.Linear(3, 2)
        self._check_outputs(model, input_dim=3)

    def test_relu_mlp(self):
        print("Running test_relu_mlp...")
        # ReLUを含むMLP: 2入力 -> 5中間 -> 1出力
        model = nn.Sequential(
            nn.Linear(2, 5),
            nn.ReLU(),
            nn.Linear(5, 1)
        )
        self._check_outputs(model, input_dim=2)

    def test_activations(self):
        print("Running test_activations...")
        # 様々な活性化関数のテスト
        activations = [
            nn.Tanh(),
            nn.Sigmoid(),
            nn.LeakyReLU(0.1),
            nn.ELU(alpha=1.0),
            nn.Softplus()
        ]
        
        for act in activations:
            model = nn.Sequential(
                nn.Linear(2, 2),
                act,
                nn.Linear(2, 1)
            )
            self._check_outputs(model, input_dim=2)

    def test_flatten(self):
        print("Running test_flatten...")
        # Flatten層のテスト (入力がベクトルの場合は実質何もしないが、動作確認)
        model = nn.Sequential(
            nn.Flatten(),
            nn.Linear(4, 2)
        )
        self._check_outputs(model, input_dim=4)

if __name__ == '__main__':
    unittest.main()
