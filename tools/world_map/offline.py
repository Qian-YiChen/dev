"""Check native-pixel stitching on previously saved screenshots, without opening the game."""

import argparse
from pathlib import Path

import cv2
import numpy as np

from .__main__ import CATALOG, MAPS, write_json, write_png
from .markers import annotate_map
from .mask import boundary_content_mask
from .scan import Viewport
from .stitch import Mosaic, RegistrationError, estimate_offset_precise

# Independently saved sample captures have unobstructed native terrain here.
# Keep the reference independent of the current capture CLI's default viewport.
REFERENCE_VIEW = (0.14, 0.17, 0.84, 0.81)


def read_image(path, flags=cv2.IMREAD_COLOR):
    image = cv2.imdecode(np.fromfile(path, np.uint8), flags)
    if image is None:
        raise ValueError(f"无法读取截图 {path}")
    return image


def check_reconstruction(image):
    height, width = image.shape[:2]
    tile_w, tile_h = width * 3 // 5, height * 2 // 3
    step_x, step_y = (width - tile_w) // 2, height - tile_h
    last_x = width - tile_w
    positions = [(0, 0), (step_x, 0), (last_x, 0), (last_x, step_y), (step_x, step_y), (0, step_y)]
    mosaic = Mosaic()
    previous = None
    x = y = 0.0
    recovered = []
    for i, (sx, sy) in enumerate(positions):
        tile = np.ascontiguousarray(image[sy:sy + tile_h, sx:sx + tile_w])
        if previous is not None:
            px, py = positions[i - 1]
            dx, dy = estimate_offset_precise(previous, tile, expected=(sx - px, sy - py))
            x, y = mosaic.align(tile, x + dx, y + dy)
        recovered.append([round(x), round(y)])
        mosaic.add(tile, round(x), round(y))
        previous = tile
    result, coverage, origin = mosaic.render()
    same_extent = origin == (0, 0) and result.shape == image.shape
    different = int(np.any(result != image, axis=2).sum()) if same_extent else None
    return result, {
        "scope": "six_overlapping_crops_from_one_game_frame",
        "size": [width, height], "tile_size": [tile_w, tile_h], "tile_origins": recovered,
        "uncovered_pixels": int(coverage.size - np.count_nonzero(coverage)),
        "different_pixels": different,
        "passed": bool(same_extent and coverage.all() and different == 0),
    }


def check_masked_replay(terrain, decoration_frame):
    """Simulate two overlapping camera positions on an unscaled real terrain crop."""
    height, width = terrain.shape[:2]
    # Both virtual client areas are 16:9. Only the HUD reference is resized.
    unit = int(min(width * 0.76 / 16, height * 0.93 / 9))
    w, h = 16 * unit, 9 * unit
    if unit < 12:
        raise ValueError("地形参考图过小，无法验证全客户区蒙版")
    step = min(width - w, w // 3)
    reference = terrain[:h, :w + step]
    decorations = cv2.resize(decoration_frame, (w, h), interpolation=cv2.INTER_AREA)
    # Independent locations of fixed HUD elements in the saved reference. Only
    # stamp their cores; the production mask must exclude them on both views.
    stamped = np.zeros((h, w), dtype=bool)
    for left, top, right, bottom in ((0.415, 0.931, 0.565, 0.936),
                                     (0.959, 0.559, 0.966, 0.57),
                                     (0.958, 0.658, 0.966, 0.67)):
        stamped[round(top * h):round(bottom * h), round(left * w):round(right * w)] = True
    views, masks = [], []
    for x in (0, step):
        view = reference[:, x:x + w].copy()
        view[stamped] = decorations[stamped]
        views.append(view)
        masks.append(boundary_content_mask(view.shape, frame=view))
    dx, dy = estimate_offset_precise(*views, expected=(step, 0), before_mask=masks[0], after_mask=masks[1])
    origin2 = round(dx), round(dy)
    mosaic = Mosaic()
    mosaic.add(views[0], 0, 0, mask=masks[0])
    mosaic.add(views[1], *origin2, mask=masks[1])
    result, coverage, origin = mosaic.render()
    cover = np.asarray(coverage, dtype=bool)
    out = np.dstack((result, cover.astype(np.uint8) * 255))

    expected = np.zeros(reference.shape[:2], dtype=bool)
    expected[:, :w] = masks[0]
    expected[:, step:step + w] |= masks[1]
    revealed = (~masks[0][:, step:]) & masks[1][:, :w - step]
    same_extent = origin == (0, 0) and result.shape == reference.shape
    different = int(np.any(result[cover] != reference[cover], axis=1).sum()) if same_extent else None
    alpha_errors = int(np.count_nonzero(cover != expected)) if same_extent else None
    leaked_hud = sum(int(np.count_nonzero(valid & stamped)) for valid in masks)
    hidden = int(cover.size - np.count_nonzero(cover))
    return out, {
        "scope": "two_simulated_client_views_from_one_native_terrain_crop_with_fixed_screen_decorations",
        "size": list(reversed(reference.shape[:2])), "simulated_client_size": [w, h],
        "expected_offset": [step, 0], "measured_offset": [dx, dy],
        "previously_hidden_pixels_revealed_by_second_frame": int(np.count_nonzero(revealed)),
        "unobserved_transparent_pixels": hidden, "wrong_alpha_pixels": alpha_errors,
        "different_observed_pixels": different, "unmasked_fixed_decoration_pixels": leaked_hud,
        "passed": bool(same_extent and origin2 == (step, 0) and different == 0 and alpha_errors == 0
                       and hidden > 0 and revealed.any() and leaked_hud == 0),
    }


def compare_frames(before, after):
    if before.shape != after.shape:
        raise ValueError("对照截图的客户区尺寸不同。")
    # On the filter screenshot, an opaque menu covers the right quarter. Verify
    # only common, unobstructed terrain in these independently captured frames.
    crop = Viewport.from_fractions(before.shape, (0.15, 0.20, 0.69, 0.76))
    region = np.zeros(before.shape[:2], dtype=bool)
    region[crop.top:crop.bottom, crop.left:crop.right] = True
    old = region & boundary_content_mask(before.shape, frame=before)
    new = region & boundary_content_mask(after.shape, frame=after)
    report = {"scope": "two_independent_game_frames_same_camera", "viewport": vars(crop)}
    try:
        dx, dy = estimate_offset_precise(before, after, expected=(0, 0), before_mask=old, after_mask=new)
    except RegistrationError as exc:
        return {**report, "registered": False, "passed": False, "reason": str(exc)}
    ix, iy = round(dx), round(dy)
    h, w = before.shape[:2]
    in_a = np.s_[max(0, iy):min(h, h + iy), max(0, ix):min(w, w + ix)]
    in_b = np.s_[max(0, -iy):min(h, h - iy), max(0, -ix):min(w, w - ix)]
    common = old[in_a] & new[in_b]
    if not common.any():
        return {**report, "registered": False, "passed": False, "reason": "没有共同可见地形"}
    error = float(cv2.absdiff(before[in_a], after[in_b])[common].mean())
    return {**report, "registered": True, "offset": [ix, iy],
            "mean_channel_difference_0_to_255": round(error, 3), "compared_pixels": int(common.sum()),
            "passed": (ix, iy) == (0, 0) and error < 5.0}


def main():
    parser = argparse.ArgumentParser(description="用已保存的游戏截图离线验证原像素拼接。")
    parser.add_argument("source", type=Path)
    parser.add_argument("--decoration-frame", type=Path, help="提供固定屏幕控件的独立实拍，默认取源截图")
    parser.add_argument("--compare", type=Path, nargs=2, metavar=("BEFORE", "AFTER"),
                        help="额外核验相同机位两次独立截图的地形重叠")
    parser.add_argument("--out", type=Path, default=MAPS / "offline-check")
    parser.add_argument("--catalog", type=Path, default=CATALOG)
    args = parser.parse_args()
    image = read_image(args.source)
    view = Viewport.from_fractions(image.shape, REFERENCE_VIEW)
    terrain = view.crop(image)
    result, report = check_reconstruction(terrain)
    report.update(source=args.source.name, viewport=vars(view))
    decoration = read_image(args.decoration_frame) if args.decoration_frame else image
    replay, masked = check_masked_replay(terrain, decoration)
    masked["decoration_source"] = (args.decoration_frame or args.source).name
    report["masked_replay"] = masked
    if args.compare:
        report["independent_frames"] = compare_frames(*(read_image(path) for path in args.compare))
        report["independent_frames"]["sources"] = [path.name for path in args.compare]
    args.out.mkdir(parents=True, exist_ok=True)
    write_png(args.out / "sample.png", result)
    replay_path = args.out / "masked-replay.png"
    write_png(replay_path, replay)
    masked["png_roundtrip_identical_including_alpha"] = bool(np.array_equal(
        replay, read_image(replay_path, cv2.IMREAD_UNCHANGED)))
    decoded = read_image(args.out / "sample.png")
    report["png_roundtrip_identical"] = bool(np.array_equal(decoded, result))
    marked, index = annotate_map(decoded, args.catalog)
    write_png(args.out / "annotated.png", marked)
    write_json(args.out / "points.json", index)
    report["all_checks_passed"] = (report["passed"] and report["png_roundtrip_identical"] and masked["passed"]
                                   and masked["png_roundtrip_identical_including_alpha"]
                                   and report.get("independent_frames", {}).get("passed", True))
    write_json(args.out / "verification.json", report)
    print(f"{args.out.resolve()}：像素差异 {report['different_pixels']}，覆盖缺口 {report['uncovered_pixels']}。")
    return 0 if report["all_checks_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
