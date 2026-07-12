"""
使用自训练 DeepLabV3+ ConvNeXt-Tiny 对 images/ 中的图片自动分割，
生成 labelme 格式 json，并将原始图片一起复制到 sam_output/。

与 sam_predict.py 的区别：
  - 使用自己的 DeepLabV3+ 模型替代 SAM
  - 直接输出正确类别标签 (shore/water/aquatic_plant/algae)，无需人工改标
  - 输出格式与 sam_predict.py 完全兼容，下游 json2mask.py 无需修改

用法:
  python scripts/deeplab_predict.py
"""
import os, sys, json, shutil
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ====================================================================
# 模型定义 (DeepLabV3+ with ConvNeXt-Tiny, 与训练时完全一致)
# ====================================================================

CLASS_NAMES = ["shore", "water", "aquatic_plant", "algae"]
NUM_CLASSES = 4


class ASPP(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        dilations = [1, 6, 12, 18]
        self.convs = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 3, padding=d, dilation=d, bias=False),
                nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True),
            ) for d in dilations
        ])
        self.global_pool = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True),
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(out_channels * 5, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True),
        )

    def forward(self, x):
        feats = [conv(x) for conv in self.convs]
        gp = self.global_pool(x)
        gp = F.interpolate(gp, size=x.shape[2:], mode="bilinear", align_corners=False)
        feats.append(gp)
        return self.fuse(torch.cat(feats, dim=1))


class DeepLabV3Plus(nn.Module):
    """DeepLabV3+ with ConvNeXt-Tiny backbone.

    ConvNeXt-Tiny stage outputs (features_only=True):
        stage1: [B, 192, H/8,  W/8]   ← low-level features
        stage3: [B, 768, H/32, W/32]  ← ASPP input
    """

    def __init__(self, num_classes=NUM_CLASSES):
        super().__init__()
        self.num_classes = num_classes

        import timm
        self.backbone = timm.create_model(
            "convnext_tiny", pretrained=False, features_only=True)

        self.aspp = ASPP(768, 256)

        self.low_level_conv = nn.Sequential(
            nn.Conv2d(192, 48, 1, bias=False),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True),
        )
        self.decoder = nn.Sequential(
            nn.Conv2d(256 + 48, 256, 3, padding=1, bias=False),
            nn.BatchNorm2d(256), nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, padding=1, bias=False),
            nn.BatchNorm2d(256), nn.ReLU(inplace=True),
        )
        self.classifier = nn.Conv2d(256, num_classes, 1)

    def forward(self, x):
        input_size = x.shape[2:]
        feats = self.backbone(x)
        low_feat = feats[1]
        x = feats[3]

        x = self.aspp(x)
        x = F.interpolate(x, size=low_feat.shape[2:], mode="bilinear", align_corners=False)
        low_feat = self.low_level_conv(low_feat)
        x = torch.cat([x, low_feat], dim=1)
        x = self.decoder(x)
        x = self.classifier(x)
        return F.interpolate(x, size=input_size, mode="bilinear", align_corners=False)


# ====================================================================
# 路径配置
# ====================================================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMG_DIR = os.path.join(BASE_DIR, "images")
OUT_DIR = os.path.join(BASE_DIR, "sam_output")
MODEL_PATH = os.path.join(BASE_DIR, "models", "best_model.pth")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ImageNet 归一化参数 (与训练时一致)
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# 需要提取轮廓的类别及 labelme 标签名
# 仅保留 aquatic_plant 和 algae —— water 是默认背景，shore 模型噪声大
ACTIVE_CLASSES = [
    (2, "aquatic_plant"),
    (3, "algae"),
]

# ---- 预标注过滤参数 ----

# 像素级置信度阈值: softmax 概率低于此值的像素视为不确定，强制归入背景 (water)
# 这是第一道过滤——低置信度像素根本不参与多边形提取
# 取值范围 [0, 1]，设为 0.0 则禁用此过滤
MIN_CONFIDENCE = 0.5

# 多边形内平均置信度阈值: 每个多边形内部所有像素的平均 softmax 概率需 ≥ 此值
# 这是第二道过滤——即使像素级过了，整体区域置信度不够也丢弃
# 取值范围 [0, 1]，设为 0.0 则禁用此过滤
MIN_POLYGON_CONFIDENCE = 0.8

# 最小面积占比 (相对于全图像素总数)
# 例如 0.001 表示多边形面积需 ≥ 全图的 0.1%
# 比绝对像素数更鲁棒——自动适配不同分辨率的图片
# 设为 0.0 则禁用此过滤
MIN_AREA_RATIO = 0.005

# 最小轮廓面积 (像素) —— 兜底硬下限，防止极小分辨率下图占比失效
MIN_CONTOUR_AREA = 200

os.makedirs(OUT_DIR, exist_ok=True)

# ====================================================================
# 加载模型
# ====================================================================

print(f"设备: {DEVICE}")
print(f"加载模型: {MODEL_PATH}")

model = DeepLabV3Plus(num_classes=NUM_CLASSES).to(DEVICE)
ckpt = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=False)
if "model_state_dict" in ckpt:
    model.load_state_dict(ckpt["model_state_dict"])
    print(f"  checkpoint: epoch={ckpt.get('epoch', '?')}, mIoU={ckpt.get('miou', '?')}")
else:
    model.load_state_dict(ckpt)
model.eval()
print("模型加载完成\n")

# ====================================================================
# 逐张推理
# ====================================================================

img_exts = (".jpg", ".jpeg", ".png", ".bmp")
files = [f for f in os.listdir(IMG_DIR) if f.lower().endswith(img_exts)]

if not files:
    print("❌ images/ 中没有图片文件")
    exit(1)

for fname in files:
    img_path = os.path.join(IMG_DIR, fname)

    # 读取图片 (np.fromfile 绕过中文路径问题)
    image = cv2.imdecode(np.fromfile(img_path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        print(f"⚠️ 无法解码: {fname}，跳过")
        continue

    h, w = image.shape[:2]

    # 预处理: BGR→RGB, /255, ImageNet 归一化
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    image_norm = (image_rgb - IMAGENET_MEAN) / IMAGENET_STD
    tensor = torch.from_numpy(image_norm).permute(2, 0, 1).unsqueeze(0).to(DEVICE)

    # 推理 + 置信度计算
    with torch.no_grad():
        logits = model(tensor)                                      # (1, 4, H, W)
        probs = logits.softmax(1)                                   # (1, 4, H, W)
        max_probs, pred = probs.max(1)                              # (1, H, W)
        max_probs = max_probs.squeeze(0).cpu().numpy()              # (H, W) 逐像素置信度
        pred = pred.squeeze(0).cpu().numpy()                        # (H, W) 硬预测

    # 像素级置信度过滤: 低置信度像素强制归入背景 (water=1)
    low_conf_pixels = 0
    if MIN_CONFIDENCE > 0.0:
        low_conf_mask = max_probs < MIN_CONFIDENCE
        low_conf_pixels = low_conf_mask.sum()
        pred[low_conf_mask] = 1

    # 移动原图到 sam_output
    shutil.copy2(img_path, os.path.join(OUT_DIR, fname))
    os.remove(img_path)

    # 构建 labelme JSON
    json_data = {
        "version": "5.0.0",
        "flags": {},
        "imagePath": fname,
        "imageData": None,
        "imageHeight": h,
        "imageWidth": w,
        "shapes": [],
    }

    for class_id, class_name in ACTIVE_CLASSES:
        bin_mask = (pred == class_id).astype(np.uint8)
        if bin_mask.sum() == 0:
            continue

        # 形态学去噪
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        bin_mask = cv2.morphologyEx(bin_mask, cv2.MORPH_OPEN, kernel)
        bin_mask = cv2.morphologyEx(bin_mask, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(bin_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        for cnt in contours:
            if len(cnt) < 6:
                continue

            area = cv2.contourArea(cnt)

            # 面积占比过滤: 相对于全图的比例
            if MIN_AREA_RATIO > 0.0:
                if area / (w * h) < MIN_AREA_RATIO:
                    continue

            # 绝对面积兜底
            if area < MIN_CONTOUR_AREA:
                continue

            # 多边形平均置信度过滤
            if MIN_POLYGON_CONFIDENCE > 0.0:
                cnt_mask = np.zeros((h, w), dtype=np.uint8)
                cv2.drawContours(cnt_mask, [cnt], -1, 1, -1)
                avg_conf = max_probs[cnt_mask == 1].mean()
                if avg_conf < MIN_POLYGON_CONFIDENCE:
                    continue

            points = cnt.squeeze().tolist()
            if len(cnt) == 1:
                points = [points]
            if not (isinstance(points[0], list) and len(points[0]) == 2):
                continue

            json_data["shapes"].append({
                "label": class_name,
                "points": points,
                "group_id": None,
                "shape_type": "polygon",
                "flags": {},
            })

    out_json = os.path.join(OUT_DIR, os.path.splitext(fname)[0] + ".json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(json_data, f, indent=2, ensure_ascii=False)

    # 统计各类别像素占比
    unique, counts = np.unique(pred, return_counts=True)
    stats = " | ".join(
        f"{CLASS_NAMES[c]}: {counts[list(unique).index(c)] / pred.size * 100:.1f}%"
        for c in unique
    )
    n_shapes = len(json_data["shapes"])
    filter_info = f"shapes={n_shapes}"
    if low_conf_pixels > 0:
        filter_info += f", low_conf_px={low_conf_pixels} ({low_conf_pixels / pred.size * 100:.1f}%)"
    print(f"✅ {fname}  [{stats}]  ({filter_info})")

print(f"\n全部完成！共处理 {len(files)} 张图片 → sam_output/")
print("可直接用 labelme 打开精修，标签已预标注为 aquatic_plant/algae。")
