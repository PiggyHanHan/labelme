#!/usr/bin/env python3
# mask_exporter.py - 输入输出均基于父目录下的 segmentation/masks
# 右键直接运行时，自动处理 脚本父目录/segmentation/masks 下的所有掩码

import os
import sys
import argparse
import numpy as np
from PIL import Image

SEG_CLASSES = ["shore", "water", "aquatic_plant", "algae"]
SEG_COLORS = {
    "shore":          (189, 183, 107),
    "water":          (0, 0, 255),
    "aquatic_plant":  (34, 139, 34),
    "algae":          (0, 255, 100),
}


def index_to_rgb(arr, valid_mask=None):
    h, w = arr.shape
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    if valid_mask is not None:
        paint = arr.copy()
        paint[~valid_mask] = 0
    else:
        paint = arr
    for i, name in enumerate(SEG_CLASSES):
        rgb[paint == i] = SEG_COLORS[name]
    return rgb


def resolve_seg_paths(input_path):
    """根据用户输入路径，推导出实际读取的掩码路径和输出路径。"""
    input_path = os.path.abspath(input_path)

    if os.path.isdir(input_path):
        dir_path = input_path.rstrip(os.sep)
        if os.path.basename(dir_path) == "masks" and os.path.basename(os.path.dirname(dir_path)) == "segmentation":
            seg_dir = dir_path
        else:
            parent = os.path.dirname(dir_path)
            seg_dir = os.path.join(parent, "segmentation", "masks")
        return seg_dir, seg_dir

    # 输入是文件
    file_dir = os.path.dirname(input_path)
    file_name = os.path.basename(input_path)
    stem, ext = os.path.splitext(file_name)

    if os.path.basename(file_dir) == "masks" and os.path.basename(os.path.dirname(file_dir)) == "segmentation":
        seg_dir = file_dir
    else:
        parent = os.path.dirname(file_dir)
        seg_dir = os.path.join(parent, "segmentation", "masks")

    actual_read_path = os.path.join(seg_dir, file_name)
    output_path = os.path.join(seg_dir, f"{stem}_colored.png")
    return actual_read_path, output_path


def save_colored_mask(arr, out_path, valid_mask=None):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    Image.fromarray(index_to_rgb(arr, valid_mask)).save(out_path)
    return out_path


def process_one(user_path, valid_mask=None):
    actual_read, out_path = resolve_seg_paths(user_path)

    if os.path.basename(user_path).lower().endswith("_colored.png"):
        print(f"跳过：{user_path} (已是彩色输出)")
        return False

    if not os.path.isfile(actual_read):
        print(f"错误：文件不存在 - {actual_read}")
        return False

    ext = os.path.splitext(actual_read)[1].lower()
    try:
        if ext == ".png":
            arr = np.array(Image.open(actual_read))
        elif ext == ".npy":
            arr = np.load(actual_read)
        else:
            print(f"不支持的文件类型：{ext}，仅支持 .png / .npy")
            return False

        if arr.ndim == 3:
            arr = arr[:, :, 0]
        elif arr.ndim != 2:
            print(f"不支持的数组维度：{arr.ndim}")
            return False

        save_colored_mask(arr, out_path, valid_mask)
        print(f"已生成：{out_path}")
        return True
    except Exception as e:
        print(f"处理失败 {actual_read}：{e}")
        return False


def process_dir(dir_path, valid_mask=None):
    seg_dir, _ = resolve_seg_paths(dir_path)

    if not os.path.isdir(seg_dir):
        print(f"错误：目录不存在 - {seg_dir}")
        return

    count = 0
    for root, _, files in os.walk(seg_dir):
        for f in files:
            if f.lower().endswith((".png", ".npy")) and not f.lower().endswith("_colored.png"):
                full_path = os.path.join(root, f)
                stem, _ = os.path.splitext(f)
                out_path = os.path.join(root, f"{stem}_colored.png")
                try:
                    ext = os.path.splitext(f)[1].lower()
                    if ext == ".png":
                        arr = np.array(Image.open(full_path))
                    else:
                        arr = np.load(full_path)

                    if arr.ndim == 3:
                        arr = arr[:, :, 0]
                    elif arr.ndim != 2:
                        continue

                    save_colored_mask(arr, out_path, valid_mask)
                    print(f"已生成：{out_path}")
                    count += 1
                except Exception as e:
                    print(f"处理失败 {full_path}：{e}")
    print(f"完成，共处理 {count} 个文件。")


def get_default_input():
    """获取默认输入目录：脚本所在目录的父目录下的 segmentation/masks"""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    parent_dir = os.path.dirname(script_dir)
    default_dir = os.path.join(parent_dir, "segmentation", "masks")
    return default_dir


def main():
    parser = argparse.ArgumentParser(description="掩码整数图 → 彩色可视化，输入输出均位于父目录下的 segmentation/masks")
    parser.add_argument(
        "input",
        nargs="?",
        default=None,
        help="输入文件(.png/.npy) 或 目录。不提供时自动使用脚本父目录下的 segmentation/masks"
    )
    parser.add_argument("--valid-mask", help="可选有效区域掩码(.png/.npy)，非有效区域显示为岸")
    args = parser.parse_args()

    # 确定实际处理的输入
    if args.input is None:
        target = get_default_input()
        print(f"未指定输入，使用默认目录：{target}")
    else:
        target = args.input

    # 加载有效掩码
    valid = None
    if args.valid_mask:
        try:
            ext = os.path.splitext(args.valid_mask)[1].lower()
            if ext == ".png":
                vm = np.array(Image.open(args.valid_mask))
            elif ext == ".npy":
                vm = np.load(args.valid_mask)
            else:
                raise ValueError("无效的有效掩码格式")
            valid = (vm > 0) if vm.dtype != bool else vm
            print(f"已加载有效掩码：{args.valid_mask}")
        except Exception as e:
            print(f"加载有效掩码失败：{e}，将忽略")

    if os.path.isfile(target):
        process_one(target, valid)
    elif os.path.isdir(target):
        process_dir(target, valid)
    else:
        print(f"错误：路径不存在 - {target}")
        sys.exit(1)


if __name__ == "__main__":
    main()