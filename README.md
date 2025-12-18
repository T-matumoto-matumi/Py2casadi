# PyTorch to CasADi Converter

`pytorch_casadi_converter.py` は、PyTorchで構築されたニューラルネットワークモデルを、最適化制御ツールキットである [CasADi](https://web.casadi.org/) のシンボリック式に変換するための軽量なユーティリティモジュールです。

これにより、学習済みのPyTorchモデルを非線形モデル予測制御 (NMPC) などの最適化問題の中に、制約条件やコスト関数の一部としてシームレスに組み込むことが可能になります。

## 主な機能

- **レイヤー変換**: `nn.Linear` (重みとバイアスの抽出・行列演算化)
- **コンテナ**: `nn.Sequential` による積層構造のサポート
- **活性化関数**: 以下の主要な活性化関数に対応
  - `ReLU`
  - `Tanh`
  - `Sigmoid`
  - `LeakyReLU`
  - `ELU`
  - `Softplus`
- **ユーティリティ**:
  - `nn.Dropout` (推論モード扱いとして恒等写像に変換)
  - `nn.Flatten` (CasADiの列ベクトル形状に合わせて変形)

## 必要要件

- Python 3.x
- PyTorch
- CasADi
- NumPy

## 使い方

以下は、PyTorchモデルを定義し、それをCasADiの数式に変換して計算を行う基本的な例です。

```python
import torch
import torch.nn as nn
import casadi as ca
from pytorch_casadi_converter import TorchToCasadi

# 1. PyTorchモデルの定義 (例: 2入力 -> 10中間 -> 1出力 のMLP)
model = nn.Sequential(
    nn.Linear(2, 10),
    nn.ReLU(),
    nn.Linear(10, 1)
)

# モデルは推論モードにしておくことを推奨 (TorchToCasadi内部でもeval()が呼ばれます)
model.eval()

# 2. コンバータの初期化
converter = TorchToCasadi(model)

# 3. CasADiシンボリック変数の作成
# 入力サイズに合わせて作成します (ここではサイズ2の列ベクトル)
x_sym = ca.SX.sym('x', 2, 1)

# 4. PyTorchモデルをCasADi式に変換
# x_sym を入力として与え、出力のCasADi式を受け取ります
y_expr = converter.predict(x_sym)

# 5. CasADi関数としてコンパイル・利用
# 数値計算だけでなく、IPOPTなどのソルバー内でも利用可能です
f = ca.Function('f', [x_sym], [y_expr])

# テスト実行
import numpy as np
input_val = np.array([0.5, -0.2])
output_val = f(input_val)

print(f"Input: {input_val}")
print(f"Output (CasADi): {output_val}")

# 確認: PyTorchでの実行結果と比較
with torch.no_grad():
    torch_output = model(torch.from_numpy(input_val).float().unsqueeze(0))
print(f"Output (PyTorch): {torch_output.item()}")
```

## クラス詳細

### `class TorchToCasadi`

PyTorchモデルをラップし、変換機能を提供するメインクラスです。

#### `__init__(self, model)`
- **引数**:
  - `model`: 変換対象のPyTorchモデル (`nn.Module`)。
- **処理**: コンストラクタ内で `model.eval()` を呼び出し、モデル内パラメータを確定させます。

#### `predict(self, x_in)`
- **引数**:
  - `x_in`: CasADiのシンボリック変数 (`ca.SX`, `ca.MX`) または数値行列 (`ca.DM`)。モデルの入力層の形状と整合性が取れている必要があります (通常は `(Features, 1)` の列ベクトル)。
- **戻り値**:
  - モデルの演算をCasADiの演算グラフとして再現した結果 (`ca.SX`, `ca.MX` 等)。

## 注意事項/制限

- **動的な制御フロー**: `if` 文などで入力値によって計算グラフが変わるような動的なモデルは、CasADiのシンボリックグラフに変換できない場合があります（標準的なCNNやMLPであれば問題ありません）。
- **未対応レイヤー**: CNN (`Conv2d`) や RNN (`LSTM`, `GRU`)、BatchNormなどは現在の実装コードに含まれていません。必要に応じて `_convert_layer` メソッドを拡張してください。
- **入力形状**: 基本的に多層パーセプトロン (MLP) を想定しており、入力は列ベクトル `(N, 1)` として扱われることを想定しています。畳み込み層などを追加する場合は、形状の取扱いに注意が必要です。
