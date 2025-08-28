#!/usr/bin/env python3
"""
環境構築確認スクリプト
"""

import sys
print(f"Python: {sys.version}")

# 基本パッケージ確認
import numpy as np
import torch
import genesis as gs

print(f"NumPy: {np.__version__}")
print(f"PyTorch: {torch.__version__}")
print(f"Genesis: {gs.__version__}")

# Genesis初期化テスト
try:
    gs.init(backend=gs.cpu)
    print("✅ Genesis初期化成功")
except Exception as e:
    print(f"❌ Genesis初期化失敗: {e}")

print("🎉 環境構築確認完了")