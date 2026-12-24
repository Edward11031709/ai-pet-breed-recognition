# AI 寵物辨識師：貓狗品種辨識

兩階段流程：先用 ResNet18-UNet 分割圈出寵物，依遮罩裁切並降低背景權重（背景 alpha = 0.18），再用 ResNet18 分類 Oxford-IIIT Pet 的 37 種品種（12 種貓 + 25 種狗）。

## 模型下載（GitHub Release）

模型檔放在本 repo 的 Releases，不需要任何金鑰即可下載：

- `resnet18_unet_pet.pth`：分割模型（Pet / Background / Border）
- `pet_breed_resnet18.pth`：品種分類模型（37 類，含品種清單與前處理參數）
- `breeds.json`：品種中英文對照

Colab 筆記本會自動從 Release 下載模型；若 Release 尚無模型，筆記本會在本機訓練，訓練完成後下載模型檔，再由組員手動上傳到 Release 更新（筆記本內不放 token）。

## 資料集

Oxford-IIIT Pet Dataset：https://www.robots.ox.ac.uk/~vgg/data/pets/

## 注意

只能辨識資料集中的 37 種品種；混種寵物會歸到最接近的品種，請參考 Top-5 機率。
