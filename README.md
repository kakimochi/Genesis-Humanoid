# Genesis-Unitree-RL

Unitree H1ヒューマノイドロボットの強化学習プロジェクト（Genesis物理エンジン使用）

## 環境セットアップ

```bash
source ./venv/bin/activate
```

## スクリプト実行ガイド

### 1. 環境確認スクリプト

#### 01_h1_check_env.py
H1ロボット環境の動作確認用スクリプト

```bash
python 01_h1_check_env.py
```

**引数**: なし  
**機能**: Genesis物理エンジンとH1ロボットモデルの基本動作を確認

---

### 2. 学習スクリプト

#### 02_h1_train.py
H1ロボットのPPO強化学習トレーニング

```bash
python 02_h1_train.py [オプション]
```

**主要引数**:
- `-e, --exp_name`: 実験名（デフォルト: "h1-walking"）
- `--headless`: ヘッドレスモード（ビューアーなし）で実行

**使用例**:
```bash
# デフォルト設定で学習開始
python 02_h1_train.py

# カスタム実験名で学習
python 02_h1_train.py -e my-h1-experiment

# ヘッドレスモードで学習（サーバー環境向け）
python 02_h1_train.py --headless
```

**出力**: `logs/{実験名}/` ディレクトリに学習済みモデルと設定ファイルを保存

---

### 3. 評価スクリプト

#### 03_h1_eval.py
学習済みモデルの評価・テスト実行

```bash
python 03_h1_eval.py [オプション]
```

**主要引数**:
- `-e, --exp_name`: 実験名（デフォルト: "h1-walking"）
- `--ckpt`: チェックポイント番号（デフォルト: 9）
- `--num_envs`: 並列環境数（デフォルト: 1）

**使用例**:
```bash
# デフォルト設定で評価
python 03_h1_eval.py

# 特定のチェックポイントを評価
python 03_h1_eval.py --ckpt 5

# カスタム実験の評価
python 03_h1_eval.py -e my-h1-experiment --ckpt 10

# 複数環境で並列評価
python 03_h1_eval.py --num_envs 4
```

**機能**: 学習済みモデルの性能評価とビジュアル確認

---

### 4. デモスクリプト

#### 04_h1_demo.py
転倒判定なしの長時間デモ実行

```bash
python 04_h1_demo.py [オプション]
```

**主要引数**:
- `-e, --exp_name`: 実験名（デフォルト: "h1-walking"）
- `--ckpt`: チェックポイント番号（デフォルト: 9）
- `--duration`: 実行時間（秒）（デフォルト: 30）

**使用例**:
```bash
# 30秒間のデモ実行
python 04_h1_demo.py

# 10秒間のデモ実行
python 04_h1_demo.py --duration 10

# 特定モデルで60秒間のデモ
python 04_h1_demo.py --ckpt 5 --duration 60

# カスタム実験のデモ
python 04_h1_demo.py -e my-h1-experiment --duration 20
```

**特徴**: 転倒判定を無効化しているため、長時間の動作観察が可能

---

### 5. テストスクリプト

#### test_h1_env.py
Genesis基本機能のテスト

```bash
python test_h1_env.py
```

**引数**: なし  
**機能**: Genesis物理エンジンの基本動作確認

---

## 実行フロー

### 1. 初回セットアップ
```bash
# 環境確認
python 01_h1_check_env.py

# 基本テスト
python test_h1_env.py
```

### 2. 学習実行
```bash
# 学習開始（約10-30分）
python 02_h1_train.py -e h1-walking
```

### 3. 結果確認
```bash
# 学習結果の評価
python 03_h1_eval.py -e h1-walking --ckpt 9

# 長時間デモ観察
python 04_h1_demo.py -e h1-walking --ckpt 9 --duration 30
```

## ファイル構成

```
Genesis-Unitree-RL/
├── 01_h1_check_env.py          # 環境確認
├── 02_h1_train.py              # 学習スクリプト
├── 03_h1_eval.py               # 評価スクリプト
├── 04_h1_demo.py               # デモスクリプト
├── test_h1_env.py              # 基本テスト
├── logs/                       # 学習結果保存
│   └── h1-walking/
│       ├── cfgs.pkl           # 設定ファイル
│       ├── model_0.pt         # 学習済みモデル
│       └── model_9.pt         # 学習済みモデル
├── urdf/plane/                 # 地面モデル
└── unitree_ros/robots/h1_description/  # H1ロボットモデル
```

## トラブルシューティング

### 依存関係エラー
```bash
pip install rsl-rl-lib==2.2.4
```

### 表示エラー（X11/Vulkan）
スクリプト内でCPUバックエンド（gs.cpu）を使用しているため、通常は問題ありません。

### モデルファイルが見つからない
先に学習を実行してください：
```bash
python 02_h1_train.py -e h1-walking
```

## 技術仕様

- **物理エンジン**: Genesis (CPU backend)
- **強化学習**: PPO (rsl-rl-lib==2.2.4)
- **ロボットモデル**: Unitree H1 (19関節)
- **制御周波数**: 50Hz
- **並列環境数**: 4096（学習時）
