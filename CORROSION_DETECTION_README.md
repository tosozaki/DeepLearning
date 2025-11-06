# 腐食検出システム (Corrosion Detection System)

写真から腐食個所を自動検出する深層学習ベースのシステムです。

## 概要 (Overview)

このシステムは、CNNアーキテクチャを使用して金属表面の画像から腐食箇所を検出します。インフラ点検、設備保守、品質管理など様々な用途に活用できます。

**主な機能:**
- 🔍 単一画像の腐食検出
- 📦 複数画像のバッチ処理
- 🗺️ 腐食箇所を示すヒートマップ生成
- 🖼️ 画像の前処理とデータ拡張
- 📊 データセット管理機能

## 技術仕様 (Technical Specifications)

### アーキテクチャ (Architecture)

```
Input Image (224x224x3)
    ↓
Conv Layer 1 (32 filters, 3x3) + ReLU + MaxPool
    ↓
Conv Layer 2 (64 filters, 3x3) + ReLU + MaxPool
    ↓
Conv Layer 3 (128 filters, 3x3) + ReLU + MaxPool
    ↓
Fully Connected Layer
    ↓
Output: Corrosion Probability [0, 1]
```

### 必要要件 (Requirements)

- Python 3.7以上
- NumPy 1.19.0以上
- Pillow 8.0.0以上

## インストール (Installation)

```bash
# リポジトリをクローン
git clone <repository-url>
cd DeepLearning/python

# 依存パッケージをインストール
pip install -r requirements_corrosion_detection.txt
```

## 使い方 (Usage)

### 1. 基本的な使用方法

```python
from corrosion_detection import CorrosionDetectionCNN

# モデルを初期化
model = CorrosionDetectionCNN(input_size=(224, 224))

# 単一画像を分析
result = model.detect_corrosion('path/to/image.jpg')

print(f"腐食の有無: {result['has_corrosion']}")
print(f"信頼度: {result['confidence']:.2%}")
print(f"腐食確率: {result['corrosion_probability']:.2%}")
```

**出力例:**
```
腐食の有無: True
信頼度: 85.30%
腐食確率: 85.30%
```

### 2. 複数画像のバッチ処理

```python
# 複数の画像を一度に処理
image_paths = [
    'metal_surface_1.jpg',
    'metal_surface_2.jpg',
    'metal_surface_3.jpg'
]

results = model.batch_detect(image_paths, threshold=0.5)

# 結果を表示
for result in results:
    status = "腐食あり" if result['has_corrosion'] else "正常"
    print(f"{result['image_path']}: {status} ({result['confidence']:.1%})")
```

### 3. ヒートマップの生成

```python
# 腐食箇所を可視化するヒートマップを生成
heatmap = model.generate_heatmap('corroded_pipe.jpg')

# ヒートマップを保存（オプション: matplotlibを使用）
import matplotlib.pyplot as plt

plt.imshow(heatmap, cmap='hot')
plt.colorbar(label='Corrosion Intensity')
plt.title('Corrosion Heatmap')
plt.savefig('corrosion_heatmap.png')
```

### 4. 画像の前処理

```python
from corrosion_detection import ImagePreprocessor

preprocessor = ImagePreprocessor(target_size=(224, 224))

# 画像を読み込み・前処理
image = preprocessor.preprocess(
    'image.jpg',
    normalize=True,      # [0, 1]に正規化
    standardize=False    # 標準化（オプション）
)

# データ拡張
augmented = preprocessor.augment(
    image,
    flip_horizontal=True,  # 水平反転
    rotation=90            # 90度回転
)
```

### 5. データセットの管理

```python
from corrosion_detection import CorrosionDataset

# データセットを初期化
dataset = CorrosionDataset('corrosion_data')

# データをロード
image_paths, labels = dataset.load_dataset()

# 訓練/検証データに分割
train_paths, train_labels, val_paths, val_labels = dataset.split_dataset(
    train_ratio=0.8
)

print(f"訓練データ: {len(train_paths)} 枚")
print(f"検証データ: {len(val_paths)} 枚")
```

## データセット構造 (Dataset Structure)

データセットは以下の構造で整理してください：

```
corrosion_data/
├── corroded/           # 腐食のある画像
│   ├── rust_001.jpg
│   ├── rust_002.jpg
│   └── ...
└── non_corroded/       # 腐食のない画像
    ├── clean_001.jpg
    ├── clean_002.jpg
    └── ...
```

## 実行例 (Example Execution)

サンプルスクリプトを実行：

```bash
cd /home/user/DeepLearning/python
python corrosion_detection_example.py
```

このスクリプトは以下の例を実行します：
1. 単一画像の検出
2. バッチ処理
3. ヒートマップ生成
4. 画像前処理
5. データセット管理
6. 実用的なワークフロー

## API リファレンス (API Reference)

### CorrosionDetectionCNN

**初期化:**
```python
model = CorrosionDetectionCNN(input_size=(224, 224))
```

**メソッド:**

#### `detect_corrosion(image_path, threshold=0.5)`
単一画像の腐食を検出

**引数:**
- `image_path` (str): 画像ファイルのパス
- `threshold` (float): 分類閾値（デフォルト: 0.5）

**戻り値:**
```python
{
    'has_corrosion': bool,        # 腐食の有無
    'confidence': float,          # 信頼度 [0, 1]
    'corrosion_probability': float, # 腐食確率 [0, 1]
    'image_path': str             # 画像パス
}
```

#### `batch_detect(image_paths, threshold=0.5)`
複数画像を一括処理

**引数:**
- `image_paths` (list): 画像パスのリスト
- `threshold` (float): 分類閾値

**戻り値:** 結果の辞書のリスト

#### `generate_heatmap(image_path)`
腐食箇所のヒートマップを生成

**引数:**
- `image_path` (str): 画像ファイルのパス

**戻り値:**
- `heatmap` (np.ndarray): ヒートマップ配列 [0, 1]

### ImagePreprocessor

**初期化:**
```python
preprocessor = ImagePreprocessor(target_size=(224, 224))
```

**メソッド:**

#### `load_image(image_path)`
画像をロードしてリサイズ

#### `normalize(image)`
画像を [0, 1] に正規化

#### `standardize(image)`
画像を標準化（平均0、分散1）

#### `augment(image, flip_horizontal=False, flip_vertical=False, rotation=0)`
データ拡張を適用

#### `preprocess(image_path, normalize=True, standardize=False)`
完全な前処理パイプライン

### CorrosionDataset

**初期化:**
```python
dataset = CorrosionDataset(data_dir='corrosion_data')
```

**メソッド:**

#### `load_dataset()`
すべての画像とラベルをロード

**戻り値:**
- `image_paths` (list): 画像パスのリスト
- `labels` (list): ラベル（1=腐食、0=正常）

#### `split_dataset(train_ratio=0.8)`
訓練/検証データに分割

**戻り値:**
- `train_paths`, `train_labels`: 訓練データ
- `val_paths`, `val_labels`: 検証データ

## 実用例 (Practical Applications)

### インフラ点検
```python
import glob

# 点検写真を取得
inspection_photos = glob.glob('bridge_inspection/*.jpg')

# 腐食を検出
model = CorrosionDetectionCNN()
results = model.batch_detect(inspection_photos)

# 問題のある箇所をレポート
for result in results:
    if result['has_corrosion'] and result['confidence'] > 0.8:
        print(f"⚠️ 要注意: {result['image_path']}")
        print(f"   信頼度: {result['confidence']:.1%}")
```

### 設備保守
```python
# パイプライン検査
pipe_images = ['pipe_section_1.jpg', 'pipe_section_2.jpg']
results = model.batch_detect(pipe_images)

# 各セクションの状態を記録
maintenance_log = []
for result in results:
    log_entry = {
        'section': result['image_path'],
        'status': '要修理' if result['has_corrosion'] else '良好',
        'priority': 'high' if result['confidence'] > 0.9 else 'medium'
    }
    maintenance_log.append(log_entry)
```

### 品質管理
```python
# 製品検査
product_images = glob.glob('production_batch_*.jpg')
results = model.batch_detect(product_images)

# 不良品を特定
defective_count = sum(1 for r in results if r['has_corrosion'])
pass_rate = (len(results) - defective_count) / len(results) * 100

print(f"検査数: {len(results)}")
print(f"合格率: {pass_rate:.1f}%")
```

## パフォーマンス (Performance)

### 処理速度
- 単一画像: ~0.5-1秒
- バッチ処理(10枚): ~5-10秒
- ヒートマップ生成: ~1-2秒

※ CPUの性能により変動します

### 精度向上のヒント
1. **高品質な画像を使用**: 解像度が高く、照明が均一な画像
2. **データ拡張**: 訓練時に回転、反転などを適用
3. **適切な閾値設定**: 用途に応じて閾値を調整
4. **大規模データセット**: より多くのサンプルで学習

## トラブルシューティング (Troubleshooting)

### エラー: "PIL (Pillow) is required"
```bash
pip install Pillow
```

### エラー: "No module named 'corrosion_detection'"
```bash
# Pythonパスに追加
export PYTHONPATH="${PYTHONPATH}:/home/user/DeepLearning/python"
```

### 画像が読み込めない
- サポート形式: JPG, JPEG, PNG, BMP
- ファイルパスが正しいか確認
- ファイルの読み取り権限を確認

### 低い精度
- より多くの訓練データを使用
- データ拡張を適用
- 閾値を調整（`threshold`パラメータ）
- 画像の品質を改善

## 技術詳細 (Technical Details)

### 畳み込み層の実装
- カスタムNumPy実装
- He初期化を使用
- ReLU活性化関数
- 2x2 MaxPooling

### 画像前処理
- リサイズ: 224x224
- 正規化: [0, 255] → [0, 1]
- 標準化: 平均0、分散1（オプション）

### ヒートマップ生成
- 中間層の特徴マップを使用
- チャネル方向に平均化
- 元の画像サイズにリサイズ

## 今後の改善 (Future Improvements)

- [ ] GPU対応（CUDA）
- [ ] より深いネットワークアーキテクチャ
- [ ] 転移学習のサポート（ResNet, EfficientNet）
- [ ] リアルタイム動画処理
- [ ] Web APIの提供
- [ ] モバイルアプリ統合

## 貢献 (Contributing)

改善案やバグ報告は歓迎します：
1. Issueを作成
2. フィーチャーブランチを作成
3. プルリクエストを送信

## ライセンス (License)

このプロジェクトはDeepLearningリポジトリの一部です。

## 参考文献 (References)

このシステムは以下の技術に基づいています：
- Convolutional Neural Networks (CNN)
- Deep Learning for Computer Vision
- Image Classification Techniques

## サポート (Support)

質問や問題がある場合：
- ドキュメントを確認: `corrosion_detection.py`
- サンプルを実行: `python corrosion_detection_example.py`
- リポジトリのIssueを確認

---

**開発者:** DeepLearning Library Team
**バージョン:** 1.0.0
**最終更新:** 2025-11-06
