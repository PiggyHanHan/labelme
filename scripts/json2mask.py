"""
从 sam_output/ 读取已精修的 json，生成灰度掩码到 segmentation/masks/，
并自动将对应原始图片复制到 segmentation/images/。

标注逻辑适配：
- 脚本假设未标注区域为水面 (water, 像素值=1)
- 初始化全图掩码为 1，然后用多边形覆盖已标注类别
- 类别映射同时支持中英文标签：
  岸 / shore -> 0
  水 / water -> 1
  水生植物 / aquatic_plant -> 2
  藻 / algae -> 3
"""
import os, json, shutil
import cv2, numpy as np

# ===== 改动1：同时加入中英文映射 =====
LABEL_MAP = {
    # 英文
    "shore": 0,
    "water": 1,
    "aquatic_plant": 2,
    "algae": 3,
    # 中文
    "岸": 0,
    "水": 1,
    "水生植物": 2,
    "藻": 3,
}
# ====================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.path.join(BASE_DIR, "sam_output")
OUT_IMG_DIR = os.path.join(BASE_DIR, "segmentation", "images")
OUT_MASK_DIR = os.path.join(BASE_DIR, "segmentation", "masks")
os.makedirs(OUT_IMG_DIR, exist_ok=True)
os.makedirs(OUT_MASK_DIR, exist_ok=True)

json_files = [f for f in os.listdir(SRC_DIR) if f.endswith('.json')]
if not json_files:
    print("❌ sam_output/ 中没有 json 文件，请先完成标注并保存。")
    exit()

for fname in json_files:
    json_path = os.path.join(SRC_DIR, fname)
    base_name = os.path.splitext(fname)[0]

    # 1. 复制对应图片到 segmentation/images
    img_copied = False
    for ext in ('.jpg', '.jpeg', '.png', '.bmp'):
        img_path = os.path.join(SRC_DIR, base_name + ext)
        if os.path.exists(img_path):
            shutil.copy2(img_path, os.path.join(OUT_IMG_DIR, base_name + ext))
            img_copied = True
            break
    if not img_copied:
        print(f"⚠️ 未找到 {fname} 对应的原始图片，跳过")
        continue

    # 2. 读取 json 并生成掩码
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    h, w = data['imageHeight'], data['imageWidth']

    # 初始化全图为水 (1)，未标注区域自动为水
    mask = np.ones((h, w), dtype=np.uint8) * LABEL_MAP["water"]

    for shape in data['shapes']:
        lbl = shape['label'].strip()          # <-- 改动2：去除前后空格，防止匹配失败
        if lbl not in LABEL_MAP:
            print(f"  未知标签 '{lbl}'，已跳过 ({fname})")
            continue

        # 改动3：水（包括中文“水”）不需要画，因为背景已经是水
        if lbl in ("water", "水"):
            continue

        pixel = LABEL_MAP[lbl]
        pts = np.array(shape['points'], dtype=np.int32)
        if len(pts) > 2:                      # 简单检查点数
            cv2.fillPoly(mask, [pts], pixel)
        else:
            print(f"  ⚠️ 多边形点数不足，跳过标签 '{lbl}' ({fname})")

    # 3. 复制 json 到 segmentation/masks/
    shutil.copy2(json_path, os.path.join(OUT_MASK_DIR, fname))

    # 4. 保存掩码 (用 imencode + tofile 绕过 OpenCV 中文路径问题)
    mask_name = base_name + '.png'
    mask_path = os.path.join(OUT_MASK_DIR, mask_name)
    success, encoded = cv2.imencode('.png', mask)
    if success:
        encoded.tofile(mask_path)
    else:
        print(f"  ❌ 编码失败: {mask_name}")

    # 5. 清理 sam_output/ 中已移动的文件
    os.remove(json_path)
    os.remove(img_path)

    # 输出该掩码包含的类别值，方便检查
    unique_vals = np.unique(mask)
    print(f"  ✅ {fname} -> {mask_name}，类别值: {unique_vals.tolist()}")

print("\n全部完成！未标注区域已自动设置为水 (1)。")