## 📋 完整使用流程（给管理人看的说明书）

### 环境准备（只需一次）
- 已安装 conda 环境 `labelme`（含 labelme, PyTorch, timm, opencv 等依赖）
- 激活环境：`conda activate labelme`
- 自训练 DeepLabV3+ 模型 `best_model.pth` 已放入 `models/`

### 第一步：原始图片入库
将待标注的无人机照片直接放入 `images/` 文件夹。

### 第二步：DeepLabV3+ 自动预标注
```bash
python scripts/deeplab_predict.py
```
**结果**：`sam_output/` 下自动生成每张图的 **原始图片 + 预标注 json**。
- 多边形已自动标好类别名（`shore` / `water` / `aquatic_plant` / `algae`），比 SAM 全标 `object` 省去大量改标时间。

### 第三步：人工精修标注
```bash
labelme sam_output
```
- 在 labelme 中打开 `sam_output` 目录。
- 每张图会自动加载预标多边形（已带正确类别名）。
- 只需调整边界轮廓，**无需逐个改标签**。
- 保存（`Ctrl+S`），json 会直接更新在 `sam_output/` 里。
- **注意**：`images/` 和 `sam_output/` 各有一份原始图片，互不影响。

### 第四步：生成训练数据包（图片 + 掩码）
```bash
python scripts/json2mask.py
```
**结果**：
- `segmentation/images/` 中自动复制了 `sam_output/` 里的图片。
- `segmentation/masks/` 中生成符合规范的 8-bit 灰度 PNG（像素值 0/1/2/3）。

### 第五步：质量检查
```bash
python scripts/check_masks.py
```
看到三个 ✅ 即表示数据完全合规，可以直接交付 `segmentation/` 文件夹。
```bash/*-*-/
python scripts/mask_exporter.py
```
上色后可肉眼检查，判断是否有细节问题。

---

## 📌 补充说明
- 如果你的类别名不是那四个英文名，请编辑 `json2mask.py` 顶部的 `LABEL_MAP` 字典。
- 如需重标某张图，直接在 `sam_output` 里修改并保存，重新运行 `json2mask.py` 即可覆盖旧掩码。
- 项目根目录下的 `images/` 始终保持原始图片不动，可当作备份。
- **备选方案**：`scripts/sam_predict.py`（SAM v1）和 `scripts/111.py`（SAM 2.1）仍保留，如需切换回 SAM 可直接使用。（**已删**）

这样你的 PyCharm 工作区就完全打通了，从头到尾命令不超过 4 条，清晰高效。
