# AI 寵物辨識師：系統與模型架構

## 系統總覽（兩階段）

```text
上傳照片
  ↓
① 分割模型 ResNet18-UNet（輸入 256×256）
  輸出 Pet / Background / Border 三類機率圖
  ↓
② 聚焦前處理
  依寵物遮罩 bounding box 方形裁切（邊距 12%）
  權重圖：寵物 1.0、邊界 0.85、背景 0.18（降低背景權重）
  縮放 224×224 + ImageNet normalization
  ↓
③ 品種模型 ResNet18 分類器
  輸出 37 種品種機率（12 種貓 + 25 種狗）
  Top-5 品種 + 貓狗機率（依品種數校正）
  ↓
Gradio 介面顯示：圈選框、遮罩疊圖、聚焦裁切圖、Top-5
```

## 資料集

- Oxford-IIIT Pet：37 種品種（12 貓、25 狗），每種約 200 張。
- 使用三種標籤：`category`（37 品種）、`binary-category`（貓/狗）、`segmentation`（trimap：1=Pet、2=Background、3=Border）。
- 切分：trainval 3,680 張依品種 stratified 80/20（seed 42）→ train 2,944 / val 736；test 3,669 張不參與訓練。

## 模型一：分割 ResNet18-UNet

- Encoder：ImageNet 預訓練 ResNet18（conv1 → bn1 → relu → maxpool → layer1~layer4），輸出 5 層特徵圖（64、64、128、256、512 通道）作為 skip connection。
- Decoder：4 個 DecoderBlock，每個 = bilinear upsample + 與 skip 特徵 concat + 兩組 3×3 Conv / BatchNorm / ReLU；通道數 512→256→128→64→64。
- 輸出層：1×1 Conv → 3 類（Pet / Background / Border），再 bilinear 放大回輸入尺寸。
- 參數量約 1,440 萬（ResNet18 骨幹約 1,118 萬 + Decoder 約 321 萬）。
- 前處理：resize 256×256、像素 0–1（不做 ImageNet normalization，推論保持一致）。
- 凍結策略：先凍結全部，再解凍 layer3、layer4 微調。
- 訓練：10 epochs、batch size 4、AdamW（lr 1e-4）、CrossEntropyLoss（類別權重 Pet/Background/Border = 1/1/2，強調邊界）、ReduceLROnPlateau。
- 成績（test）：Mean IoU 約 0.793、Mean Dice 約 0.877、Pixel Accuracy 約 0.925。

## 聚焦前處理（兩模型之間）

- 依 pet 機率 > 0.5 的像素算 bounding box，方形裁切並外擴 12% 邊距，避免切掉耳朵尾巴。
- 權重圖（推論時為柔和版）：`weight = 0.18 + 0.82 × clip(p_pet + 0.85 × p_border)`，背景只保留 18% 亮度，分類模型專注看寵物本體。
- 裁切後 pad 成正方形、縮放 224×224，做 ImageNet normalization（mean 0.485/0.456/0.406、std 0.229/0.224/0.225）。

## 模型二：品種分類 ResNet18

- 骨幹：ImageNet 預訓練 ResNet18（conv1、bn1、layer1、layer2 凍結；layer3、layer4 微調）。
- 分類頭：Dropout(0.2) + Linear(512 → 37)。
- 參數量約 1,170 萬。
- 訓練資料增強：水平翻轉、±8° 旋轉、遮罩隨機平移 ±6px（模擬分割誤差）、背景 alpha 隨機 0.10–0.30、裁切邊距隨機 0.05–0.20、亮度/對比 jitter。
- 訓練：最多 18 epochs、batch size 32、AdamW（骨幹 lr 3e-4、分類頭 lr 1e-3）、CosineAnnealingLR、CrossEntropyLoss（label smoothing 0.05）、AMP 混合精度、early stopping（patience 5），保存最佳 val 權重。
- 成績：最佳 val accuracy 90.9%；test 理想遮罩 Top-1 89.6%、Top-5 98.7%、貓狗分辨 99.5%；端到端（分割自己圈，完整 test 3,669 張）Top-1 約 85.6%。

## 貓狗機率校正

貓只有 12 種、狗有 25 種，直接把品種機率加總，狗會因品種多而占便宜（曾出現「最像孟買貓，但狗 50.1%」）。因此貓狗機率先除以品種數再正規化，假設貓狗先驗各半：

```text
cat_adj = cat_sum / 12
dog_adj = dog_sum / 25
cat_prob = cat_adj / (cat_adj + dog_adj)
```

## 系統組成與部署

| 元件 | 說明 |
|---|---|
| 訓練 notebook | `W10作業_第2組_品種辨識_GitHub版.ipynb`（Part 1 分割 + Part 2 品種） |
| 推論 notebook | `pet_breed_inference.ipynb`（含 Gradio 段落，全部在 Colab 內執行） |
| Gradio app | `app.py` + `requirements.txt`（本機 / Hugging Face Spaces 備用） |
| 模型存放 | GitHub Release `model-v1`：`resnet18_unet_pet.pth`（55 MB）、`pet_breed_resnet18.pth`（42.8 MB）、`breeds.json` |
| 模型下載 | 公開 Release URL 直接下載，不需要金鑰；notebook 啟動時自動下載 |
| 執行環境 | Colab 免費 Tesla T4 GPU；第一次完整訓練分割約 9 分鐘、品種約 16 分鐘 |

## 限制

- 只能辨識 Oxford-IIIT Pet 的 37 種品種；混種寵物會歸到最接近的品種，請參考 Top-5。
- 多隻寵物同框或寵物太小時，分割圈選可能不準，端到端成績因此比理想遮罩低約 4%。
- 外型相近品種容易混淆，例如美國比特鬥牛梗 vs 斯塔福郡鬥牛梗、俄羅斯藍貓 vs 英國短毛貓。

## 其他貓 / 其他狗（開放集判定）

不在 37 種清單內的品種，若 Top-1 品種機率低於門檻 0.35，判定為「其他貓」或「其他狗」（以校正後貓狗機率決定），同時顯示最接近的清單內品種供參考。Gradio 網頁另有「可辨識的 37 種品種」清單區塊。

## 學習曲線

訓練 notebook 內含學習曲線儲存格（品種訓練儲存格之後），直接在 Colab 畫 2×2 圖：分割 Loss、分割 Val Pixel Accuracy、品種 Train Loss、品種 Val Top-1/Top-5。第一次訓練：分割 Train Loss 0.3663→0.1343、Val Pixel Acc 0.9100→0.9459；品種 Loss 1.5509→0.2844、最佳 Val Acc 0.9090（epoch 16）。
