"""Select stitchable map pixels from a closed-panel adventure-map client frame."""

import argparse
import math
from pathlib import Path

import cv2
import numpy as np


def _client_size(shape, frame):
    height, width = shape[:2]
    if min(height, width) <= 0:
        raise ValueError("地图画面宽度和高度必须大于零。")
    if frame is not None and (
        frame.shape[:2] != (height, width) or frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8
    ):
        raise ValueError("地图蒙版需要与目标尺寸相同的 8 位 BGR 客户区画面。")
    return height, width


def map_content_mask(shape, frame=None):
    """Return an independent H×W boolean mask for the unobstructed center of the map."""
    height, width = _client_size(shape, frame)

    # All four insets are continuous. At 1080p the upper tracker can extend to
    # y=155, and the lower map-selector decoration starts around y=863.
    horizontal_inset = math.ceil(width * 0.13)
    top = math.ceil(height * 0.15)
    bottom = height - math.ceil(height * 0.22)
    mask = np.zeros((height, width), np.bool_)
    mask[top:bottom, horizontal_inset : width - horizontal_inset] = True
    return mask


def boundary_content_mask(shape, frame=None):
    """Keep terrain between the tracking rails, with cutouts for fixed HUD that protrudes inward."""
    height, width = _client_size(shape, frame)
    # Distances from the corresponding client edge, measured in 1920×1080 captures.
    # Tracking badges slide along all four rails as the map pans. Their position
    # in a single frame cannot be reused as a fixed cutout for the next frame.
    def x(distance):
        return math.ceil(width * distance / 1920)

    def y(distance):
        return math.ceil(height * distance / 1080)

    keep = np.zeros((height, width), dtype=bool)
    keep[y(162):height - y(168), x(176):width - x(176)] = True
    keep[:y(216), :x(352)] = False                       # Upper-left status and refresh arrow.
    keep[height - y(272):, :x(208)] = False              # Duel button and compass.
    keep[height - y(240):, width - x(332):] = False      # World-map selector and its clouds.
    return keep


def main():
    parser = argparse.ArgumentParser(description="从已有的冒险地图截图生成内容蒙版与半透明排除区域预览。")
    parser.add_argument("image", type=Path, help="已关闭筛选面板的完整游戏客户区截图")
    parser.add_argument("--boundary", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--output", type=Path, default=Path("assets/map/offline-check"), help="输出目录")
    args = parser.parse_args()
    frame = cv2.imdecode(np.fromfile(args.image, np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        parser.error(f"无法读取截图 {args.image}")
    valid = boundary_content_mask(frame.shape, frame)
    shaded = frame.copy()
    tint = np.full_like(frame, (45, 36, 225))
    shaded[~valid] = cv2.addWeighted(frame, 0.40, tint, 0.60, 0)[~valid]
    args.output.mkdir(parents=True, exist_ok=True)
    for name, image in (("content-mask.png", valid.astype(np.uint8) * 255), ("mask-preview.png", shaded),
                        ("masked.png", cv2.copyTo(frame, valid.astype(np.uint8)))):
        success, data = cv2.imencode(".png", image)
        if not success:
            raise RuntimeError(f"无法编码 {name}")
        data.tofile(args.output / name)
    print(f"可用地图像素 {valid.mean():.1%}，已写入 {args.output}。白色为有效像素，预览中的红色为排除区。")


if __name__ == "__main__":
    main()
