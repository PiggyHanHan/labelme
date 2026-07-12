"""
检查 segmentation/ 下的 images 和 masks 是否合规。
"""
import os, cv2, numpy as np


def imread_safe(path, flags=cv2.IMREAD_COLOR):
    """绕过 OpenCV 中文路径问题的读取函数"""
    data = np.fromfile(path, dtype=np.uint8)
    img = cv2.imdecode(data, flags)
    return img


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMG_DIR = os.path.join(BASE_DIR, "segmentation", "images")
MASK_DIR = os.path.join(BASE_DIR, "segmentation", "masks")

imgs = {os.path.splitext(f)[0]: f for f in os.listdir(IMG_DIR)
        if f.lower().endswith(('.jpg','.jpeg','.png','.bmp'))}
masks = {os.path.splitext(f)[0]: f for f in os.listdir(MASK_DIR)
         if f.endswith('.png') and not f.lower().endswith('_colored.png')}

img_ids = set(imgs.keys())
mask_ids = set(masks.keys())
only_img = img_ids - mask_ids
only_mask = mask_ids - img_ids

print("="*40)
if only_img:
    print(f"❌ 有图像无掩码: {only_img}")
else:
    print("✅ 图像与掩码文件名一一对应")
if only_mask:
    print(f"❌ 有掩码无图像: {only_mask}")

invalid_pixels = []
for mid in mask_ids:
    m = imread_safe(os.path.join(MASK_DIR, masks[mid]), cv2.IMREAD_GRAYSCALE)
    if not set(np.unique(m)).issubset({0,1,2,3}):
        invalid_pixels.append(mid)
if invalid_pixels:
    print(f"❌ 掩码像素值非法: {invalid_pixels}")
else:
    print("✅ 所有掩码像素值均在 0~3 之间")

size_mismatch = []
for mid in mask_ids:
    if mid not in imgs: continue
    img = imread_safe(os.path.join(IMG_DIR, imgs[mid]))
    mask = imread_safe(os.path.join(MASK_DIR, masks[mid]), cv2.IMREAD_GRAYSCALE)
    if img.shape[:2] != mask.shape[:2]:
        size_mismatch.append(mid)
if size_mismatch:
    print(f"❌ 尺寸不一致: {size_mismatch}")
else:
    print("✅ 所有图像与掩码尺寸一致")
print("="*40)