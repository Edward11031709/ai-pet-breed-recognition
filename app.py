"""
AI 寵物辨識師 Gradio 介面

流程：分割模型圈出寵物 → 裁切並降低背景權重（alpha=0.18）→ 品種模型辨識 37 種品種。
模型自動從 GitHub Release 下載（公開下載，不需要金鑰）。

本機執行：pip install -r requirements.txt && python app.py
Colab 執行：見 pet_breed_inference.ipynb 的 Gradio 段落。
"""
import urllib.request
from pathlib import Path

import gradio as gr
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageOps
from torchvision.models import resnet18
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF

GITHUB_OWNER = "Edward11031709"
GITHUB_REPO = "ai-pet-breed-recognition"
GITHUB_RELEASE_TAG = "model-v1"
BACKGROUND_ALPHA = 0.18
BORDER_WEIGHT = 0.85
CROP_MARGIN = 0.12
OTHER_SIM_THRESHOLD = 0.88   # 與最近品種特徵中心的相似度門檻
OTHER_PROB_THRESHOLD = 0.60  # 搭配 Top-1 機率門檻判定其他貓/其他狗
OTHER_SIM_HARD = 0.82        # 相似度低於此值直接判定其他貓/其他狗
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_DIR = Path(__file__).resolve().parent / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)


def release_url(filename):
    return (f"https://github.com/{GITHUB_OWNER}/{GITHUB_REPO}"
            f"/releases/download/{GITHUB_RELEASE_TAG}/{filename}")


def download(filename):
    dest = MODEL_DIR / filename
    if not dest.exists() or dest.stat().st_size == 0:
        print(f"下載 {release_url(filename)}")
        urllib.request.urlretrieve(release_url(filename), dest)
    return dest


# --- 分割模型架構（與訓練時相同）---
class DecoderBlock(nn.Module):
    def __init__(self, in_channels, skip_channels, out_channels):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels + skip_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True),
        )

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat([x, skip], dim=1))


class ResNet18Encoder(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.conv1, self.bn1, self.relu, self.maxpool = (
            backbone.conv1, backbone.bn1, backbone.relu, backbone.maxpool)
        self.layer1, self.layer2 = backbone.layer1, backbone.layer2
        self.layer3, self.layer4 = backbone.layer3, backbone.layer4

    def forward(self, x):
        x0 = self.relu(self.bn1(self.conv1(x)))
        x1 = self.layer1(self.maxpool(x0))
        x2 = self.layer2(x1)
        x3 = self.layer3(x2)
        x4 = self.layer4(x3)
        return x0, x1, x2, x3, x4


class ResNet18UNet(nn.Module):
    def __init__(self, encoder, num_classes=3):
        super().__init__()
        self.encoder = encoder
        self.decoder4 = DecoderBlock(512, 256, 256)
        self.decoder3 = DecoderBlock(256, 128, 128)
        self.decoder2 = DecoderBlock(128, 64, 64)
        self.decoder1 = DecoderBlock(64, 64, 64)
        self.final_conv = nn.Conv2d(64, num_classes, 1)

    def forward(self, x):
        x0, x1, x2, x3, x4 = self.encoder(x)
        d = self.decoder4(x4, x3)
        d = self.decoder3(d, x2)
        d = self.decoder2(d, x1)
        d = self.decoder1(d, x0)
        d = F.interpolate(d, size=x.shape[2:], mode="bilinear", align_corners=False)
        return self.final_conv(d)


def build_breed_model(num_classes=37):
    model = resnet18(weights=None)
    model.fc = nn.Sequential(nn.Dropout(0.2), nn.Linear(model.fc.in_features, num_classes))
    return model


# --- 載入模型 ---
seg_model = ResNet18UNet(ResNet18Encoder(resnet18(weights=None)), num_classes=3).to(device)
seg_state = torch.load(download("resnet18_unet_pet.pth"),
                       map_location=device, weights_only=True)
if isinstance(seg_state, dict) and "model_state_dict" in seg_state:
    seg_state = seg_state["model_state_dict"]
seg_model.load_state_dict(seg_state)
seg_model.eval()

breed_ckpt = torch.load(download("pet_breed_resnet18.pth"),
                        map_location=device, weights_only=True)
breed_model = build_breed_model(37).to(device)
breed_model.load_state_dict(breed_ckpt["model_state_dict"])
breed_model.eval()

BREED_NAMES_EN = breed_ckpt["classes_en"]

# 品種特徵中心（開放集判定用）：從 GitHub repo 下載
proto_path = MODEL_DIR / "breed_prototypes.npz"
if not proto_path.exists() or proto_path.stat().st_size == 0:
    urllib.request.urlretrieve(
        f"https://raw.githubusercontent.com/{GITHUB_OWNER}/{GITHUB_REPO}/main/breed_prototypes.npz",
        proto_path)
PROTOTYPES = np.load(proto_path)["prototypes"]  # 37 x 512
BACKGROUND_ALPHA = breed_ckpt.get("background_alpha", BACKGROUND_ALPHA)
CROP_MARGIN = breed_ckpt.get("crop_margin", CROP_MARGIN)

CAT_BREEDS = {"Abyssinian", "Bengal", "Birman", "Bombay", "British Shorthair",
              "Egyptian Mau", "Maine Coon", "Persian", "Ragdoll", "Russian Blue",
              "Siamese", "Sphynx"}
CAT_INDICES = [i for i, n in enumerate(BREED_NAMES_EN) if n in CAT_BREEDS]
BREED_NAMES_ZH = {
    "Abyssinian": "阿比西尼亞貓", "American Bulldog": "美國鬥牛犬",
    "American Pit Bull Terrier": "美國比特鬥牛梗", "Basset Hound": "巴吉度獵犬",
    "Beagle": "米格魯", "Bengal": "孟加拉貓", "Birman": "伯曼貓", "Bombay": "孟買貓",
    "Boxer": "拳師犬", "British Shorthair": "英國短毛貓", "Chihuahua": "吉娃娃",
    "Egyptian Mau": "埃及貓", "English Cocker Spaniel": "英國可卡犬",
    "English Setter": "英格蘭雪達犬", "German Shorthaired": "德國短毛指示犬",
    "Great Pyrenees": "大白熊犬", "Havanese": "哈瓦那犬", "Japanese Chin": "日本狆",
    "Keeshond": "荷蘭毛獅犬", "Leonberger": "蘭伯格犬", "Maine Coon": "緬因貓",
    "Miniature Pinscher": "迷你杜賓", "Newfoundland": "紐芬蘭犬", "Persian": "波斯貓",
    "Pomeranian": "博美犬", "Pug": "巴哥犬", "Ragdoll": "布偶貓",
    "Russian Blue": "俄羅斯藍貓", "Saint Bernard": "聖伯納犬", "Samoyed": "薩摩耶犬",
    "Scottish Terrier": "蘇格蘭梗", "Shiba Inu": "柴犬", "Siamese": "暹羅貓",
    "Sphynx": "斯芬克斯貓", "Staffordshire Bull Terrier": "斯塔福郡鬥牛梗",
    "Wheaten Terrier": "軟毛麥色梗", "Yorkshire Terrier": "約克夏梗",
}


def breed_display(idx):
    en = BREED_NAMES_EN[idx]
    return f"{BREED_NAMES_ZH.get(en, en)}（{en}）"


def bbox_from_bool_mask(mask_bool, margin_ratio):
    h, w = mask_bool.shape
    ys, xs = np.where(mask_bool)
    if len(xs) == 0:
        return 0, 0, w, h
    x0, x1 = xs.min(), xs.max() + 1
    y0, y1 = ys.min(), ys.max() + 1
    side = max(x1 - x0, y1 - y0) * (1 + 2 * margin_ratio)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    left, top = int(round(cx - side / 2)), int(round(cy - side / 2))
    right, bottom = int(round(cx + side / 2)), int(round(cy + side / 2))
    if left < 0:
        right -= left; left = 0
    if top < 0:
        bottom -= top; top = 0
    if right > w:
        left -= right - w; right = w
    if bottom > h:
        top -= bottom - h; bottom = h
    return max(left, 0), max(top, 0), min(right, w), min(bottom, h)


@torch.no_grad()
def predict(image):
    """Gradio 回呼：回傳 (圈選圖, 遮罩疊圖, 聚焦裁切圖, Top-5 品種, 貓狗機率文字)。"""
    if image is None:
        raise gr.Error("請先上傳一張貓或狗的照片。")
    image = image.convert("RGB")
    w, h = image.size

    # ① 分割：訓練時未做 ImageNet normalization，推論保持一致
    x = TF.resize(image, (256, 256), interpolation=InterpolationMode.BILINEAR)
    x = TF.to_tensor(x).unsqueeze(0).to(device)
    probs = F.softmax(seg_model(x), dim=1)[0].cpu()
    probs = F.interpolate(probs.unsqueeze(0), size=(h, w),
                          mode="bilinear", align_corners=False)[0].numpy()
    pet_prob, border_prob = probs[0], probs[2]

    # ② 聚焦裁切 + 背景降權
    foreground = np.clip(pet_prob + BORDER_WEIGHT * border_prob, 0, 1)
    weight = BACKGROUND_ALPHA + (1 - BACKGROUND_ALPHA) * foreground
    bbox = bbox_from_bool_mask(pet_prob > 0.5, CROP_MARGIN)
    img_np = np.asarray(image, dtype=np.float32)
    focused_np = np.clip(img_np * weight[..., None], 0, 255).astype(np.uint8)
    focused = ImageOps.pad(Image.fromarray(focused_np).crop(bbox), (224, 224),
                           method=Image.BILINEAR)

    # ③ 品種分類
    x = TF.normalize(TF.to_tensor(focused), IMAGENET_MEAN, IMAGENET_STD)
    breed_probs = F.softmax(breed_model(x.unsqueeze(0).to(device)), dim=1)[0].cpu().numpy()
    # 特徵中心相似度（開放集判定）
    with torch.no_grad():
        feat = breed_model.conv1(x.unsqueeze(0).to(device))
        feat = breed_model.maxpool(breed_model.relu(breed_model.bn1(feat)))
        feat = breed_model.layer4(breed_model.layer3(breed_model.layer2(breed_model.layer1(feat))))
        emb = breed_model.avgpool(feat).flatten(1)[0].cpu().numpy()
    emb = emb / (np.linalg.norm(emb) + 1e-8)
    max_sim = float((PROTOTYPES @ emb).max())
    top_idx = np.argsort(breed_probs)[::-1][:5]
    top5 = {breed_display(int(i)): float(breed_probs[i]) for i in top_idx}
    # 貓狗機率校正：貓 12 種、狗 25 種，直接加總會讓狗占便宜，
    # 除以品種數再正規化，假設貓狗先驗各半。
    cat_raw = float(breed_probs[CAT_INDICES].sum())
    cat_adj = cat_raw / len(CAT_INDICES)
    dog_adj = (1 - cat_raw) / (len(BREED_NAMES_EN) - len(CAT_INDICES))
    cat_prob = cat_adj / (cat_adj + dog_adj)
    top_prob = float(breed_probs[top_idx[0]])
    if (max_sim < OTHER_SIM_THRESHOLD and top_prob < OTHER_PROB_THRESHOLD) or max_sim < OTHER_SIM_HARD:
        other_label = "其他貓" if cat_prob >= 0.5 else "其他狗"
        verdict = (f"判定：**{other_label}**（不在 37 種清單內，"
                   f"最接近的品種是 {breed_display(int(top_idx[0]))} {top_prob:.1%}）")
    else:
        verdict = f"最像：**{breed_display(int(top_idx[0]))}**（{top_prob:.1%}）"
    species_text = (f"### 貓的機率 {cat_prob:.1%}｜狗的機率 {1 - cat_prob:.1%}（品種數校正）\n"
                    + verdict)

    # 視覺化：圈選框與遮罩疊圖
    boxed = image.copy()
    draw = ImageDraw.Draw(boxed)
    line = max(3, min(w, h) // 120)
    draw.rectangle(bbox, outline=(0, 255, 0), width=line)

    overlay_np = img_np.copy()
    green = np.zeros_like(img_np)
    green[..., 1] = 255
    alpha_map = (pet_prob * 0.45)[..., None]
    overlay_np = overlay_np * (1 - alpha_map) + green * alpha_map
    overlay = Image.fromarray(np.clip(overlay_np, 0, 255).astype(np.uint8))

    return boxed, overlay, focused, top5, species_text


with gr.Blocks(title="AI 寵物辨識師") as demo:
    gr.Markdown(
        "# 🐾 AI 寵物辨識師\n"
        "上傳一張貓或狗的照片，模型會先圈出寵物、裁切並降低背景權重，"
        "再辨識 37 種品種（12 種貓 + 25 種狗）。\n\n"
        "成績：品種 test Top-1 89.6%（理想遮罩）／端到端 85.6%，貓狗分辨 99.5%。"
        "只能辨識 Oxford-IIIT Pet 的 37 種品種，混種會歸到最接近的品種，請參考 Top-5。"
    )
    cat_list = "、".join(breed_display(i) for i in CAT_INDICES)
    dog_list = "、".join(breed_display(i) for i in range(len(BREED_NAMES_EN))
                         if i not in CAT_INDICES)
    with gr.Accordion("可辨識的 37 種品種（點開查看）", open=False):
        gr.Markdown(f"**貓（12 種）**：{cat_list}\n\n**狗（25 種）**：{dog_list}\n\n另外還有 **其他貓** 與 **其他狗** 兩類：不在清單內的品種，若模型信心不足會歸到這兩類，仍會判斷是貓還是狗。")
    with gr.Row():
        with gr.Column():
            input_image = gr.Image(type="pil", label="上傳寵物照片")
            run_btn = gr.Button("開始辨識", variant="primary")
            species_md = gr.Markdown()
        with gr.Column():
            top5_label = gr.Label(num_top_classes=5, label="Top-5 品種")
    with gr.Row():
        boxed_image = gr.Image(type="pil", label="① 圈出寵物")
        overlay_image = gr.Image(type="pil", label="② 分割遮罩疊圖")
        focused_image = gr.Image(type="pil", label="③ 聚焦裁切（背景降權）")

    run_btn.click(
        fn=predict,
        inputs=input_image,
        outputs=[boxed_image, overlay_image, focused_image, top5_label, species_md],
    )
    input_image.change(
        fn=lambda img: predict(img) if img is not None else (None, None, None, None, ""),
        inputs=input_image,
        outputs=[boxed_image, overlay_image, focused_image, top5_label, species_md],
    )

if __name__ == "__main__":
    demo.launch()
