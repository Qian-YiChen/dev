"""Entry point for capturing and annotating the visible game map."""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np

from .markers import annotate_map
from .mask import boundary_content_mask
from .scan import ScanError, Viewport

ROOT = Path(__file__).resolve().parents[2]
MAPS = ROOT / "assets" / "map"
CATALOG = ROOT / "user_data" / "world_map" / "markers"
DEFAULT_VIEW = (0, 0, 1, 1)


def write_png(path, image):
    ok, encoded = cv2.imencode(".png", image, [cv2.IMWRITE_PNG_COMPRESSION, 3])
    if not ok:
        raise OSError(f"无法编码 PNG：{path}")
    temp = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        encoded.tofile(temp)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def write_json(path, data):
    temp = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        temp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def load_filter_pages(game, image, catalog):
    from .legend import is_adventure_map, read_legend

    h, w = image.shape[:2]
    game.click((round(w * 0.963), round(h * 0.57)))
    page = game.frame()
    found = set(read_legend(page, catalog))
    for _ in range(10):
        game.scroll((round(w * 0.88), round(h * 0.68)), -4)
        new_page = game.frame()
        # Compare the labels in the list; ticks and cursor animation are farther right.
        rows = np.s_[round(h * 0.18):round(h * 0.84), round(w * 0.78):round(w * 0.865)]
        if np.mean(cv2.absdiff(page[rows], new_page[rows])) < 0.6:
            break
        found.update(read_legend(new_page, catalog))
        page = new_page
    game.click((round(w * 0.43), round(h * 0.54)))
    if not is_adventure_map(game.frame()):
        raise ScanError("读取图例后未能返回冒险地图。")
    print(f"从游戏筛选面板读取了 {len(found)} 类图例。", flush=True)


def with_coverage(image, coverage):
    if coverage is None or coverage.all():
        return image
    return np.dstack((image, coverage.astype(np.uint8) * 255))


def verify_clean_frame(frame):
    from .legend import is_adventure_map
    from .zoom import require_maximum

    require_maximum(frame)
    if not is_adventure_map(frame):
        raise ScanError("未确认当前画面为已收起侧栏的冒险地图。")


def save_annotations(image, directory, catalog, coverage=None):
    overlay, report = annotate_map(image, catalog, coverage=coverage)
    write_png(directory / "annotated.png", with_coverage(overlay, coverage))
    write_json(directory / "points.json", report)
    print(f"标注状态 {report['status']}，共 {len(report['points'])} 个匹配点。")


def _boundary_coverage(boundary, coverage, origin):
    """Verify the target and return its bounded raster for the native interior PNG."""
    if not isinstance(boundary, dict) or (
        boundary.get("phase") != "complete" or boundary.get("status") != "closed"
        or boundary.get("open_endpoints") != [] or boundary.get("junctions") != []
        or boundary.get("unresolved_components") != 0 or boundary.get("interior_unobserved_after_fill") != 0
        or not isinstance(boundary.get("interior_pixels"), int) or boundary["interior_pixels"] <= 0
    ):
        return None, "缺少起始红线唯一闭合、无开口及内部补拍完成的证据。", None
    try:
        points = np.asarray(boundary.get("polygon_map_pixels"))
    except (TypeError, ValueError):
        return None, "已验证的红线多边形坐标无效。", None
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < 3 or not np.issubdtype(points.dtype, np.integer):
        return None, "缺少已验证的红线多边形坐标。", None
    points = points - np.asarray(origin)
    h, w = coverage.shape
    if np.any(points < 0) or np.any(points[:, 0] >= w) or np.any(points[:, 1] >= h):
        return None, "红线多边形超出导出拼图范围。", None
    points = points.astype(np.int32)
    if cv2.contourArea(points) <= 0:
        return None, "红线多边形没有可验证的内部面积。", None
    x, y, pw, ph = cv2.boundingRect(points)
    valid = coverage[y:y+ph, x:x+pw]
    polygon = np.zeros((ph, pw), dtype=np.uint8)
    cv2.fillPoly(polygon, [points - np.array([x, y], dtype=np.int32)], 1)
    missing = 0 if valid.all() else int(np.count_nonzero(polygon[~valid]))
    if missing:
        return missing, f"已闭合的目标多边形中仍有 {missing:,} 个像素未拍到。", None
    return 0, None, (x, y, polygon)


def export(scan, directory, catalog, *, error=None, landmarks=False, interior_copy=False):
    rectangle = getattr(scan, "rectangle_report", None)
    report = {
        "status": "incomplete",
        "scope": "camera_rectangle" if rectangle is not None else "red_boundary",
        "map_content": "landmarks" if landmarks else "clean",
        "client_size": list(reversed(scan.shape)),
        "viewport": vars(scan.viewport),
        "moves": scan.moves,
        "tiles": len(scan.positions),
        "rows_started": scan.rows,
        "error": error,
    }
    if getattr(scan, "landmark_layers", None) is not None:
        report["landmark_layers"] = scan.landmark_layers
    if getattr(scan, "terrain_report", None) is not None:
        report["terrain"] = scan.terrain_report
    if hasattr(scan, "boundary_report"):
        report["boundary"] = scan.boundary_report
    if rectangle is not None:
        report["rectangle"] = rectangle
    rejected = getattr(scan, "rejected_frame", None)
    if rejected is not None:
        from src.config import make_bottom_left_black

        filename = "viewport-rejected.png"
        write_png(directory / filename, make_bottom_left_black(rejected.copy()))
        error = error or "游戏视口未通过校验。"
        report["error"] = error
        report["rejected_viewport"] = {"file": filename, "reason": error}
    if not scan.positions:
        write_json(directory / "capture.json", report)
        return False
    if scan.failed_pair is not None:
        for name, (tile, valid) in zip(("before", "after"), scan.failed_pair, strict=True):
            diagnostic = tile.copy()
            diagnostic[~valid] = 0
            write_png(directory / f"overlap-{name}.png", diagnostic)
    image, coverage, origin = scan.mosaic.render()
    missing = int(coverage.size - np.count_nonzero(coverage))
    # Unseen border decorations can only be filled if terrain can be panned
    # farther. Distinguish these areas from holes surrounded by sampled terrain.
    interior = 0
    if missing:
        holes = np.pad((~coverage).astype(np.uint8), 1, constant_values=1)
        cv2.floodFill(holes, None, (0, 0), 2)
        interior = int(np.count_nonzero(holes == 1))
    boundary_crop = None
    if rectangle is None:
        missing_target, coverage_error, boundary_crop = _boundary_coverage(report.get("boundary"), coverage, origin)
        report["boundary_uncovered_pixels"] = missing_target
    else:
        missing_target, coverage_error = scan.validate_coverage(coverage, origin)
        report["rectangle_uncovered_pixels"] = missing_target
    report["error"] = error or coverage_error
    complete = scan.finished and not report["error"]
    report.update(status="complete" if complete else "incomplete", uncovered_pixels=missing,
                  origin=list(origin), size=[image.shape[1], image.shape[0]],
                  tile_grid_col_row=scan.grid_ids,
                  tile_origins=[[x - origin[0], y - origin[1]] for x, y in scan.positions])
    report["zoom_verified_each_frame"] = scan.verify_frame is not None
    report.update(interior_uncovered_pixels=interior, border_uncovered_pixels=missing - interior)
    if scan.pan is not None:
        report["pan"] = vars(scan.pan)
    name = "map.png" if complete else "partial.png"
    write_png(directory / name, with_coverage(image, coverage))
    if complete and boundary_crop is not None and interior_copy:
        x, y, polygon = boundary_crop
        h, w = polygon.shape
        cropped = cv2.cvtColor(image[y:y+h, x:x+w], cv2.COLOR_BGR2BGRA)
        cropped[polygon == 0] = 0
        write_png(directory / "map-interior.png", cropped)
        report["boundary_crop"] = {"file": "map-interior.png", "offset_in_map": [x, y], "size": [w, h]}
    if landmarks and (complete or len(scan.positions) > 1):
        save_annotations(image, directory, catalog, coverage=coverage)
    write_json(directory / "capture.json", report)
    return complete


def parser():
    p = argparse.ArgumentParser(description="以最大缩放逐屏记录世界地图并导出无损 PNG。")
    commands = p.add_subparsers(dest="command", required=True)
    capture = commands.add_parser("capture", help="在当前图层首先确认外围，再补齐内部像素")
    capture.add_argument("--out", type=Path, default=MAPS, help="新建本次结果目录的位置")
    capture.add_argument("--catalog", type=Path, default=CATALOG)
    capture.add_argument("--landmarks", action="store_true", help="采集带游戏地标的图层，并额外导出标注图和点位表")
    capture.add_argument("--refresh-legend", action="store_true", help="重新读取当前地图筛选图例")
    mode = capture.add_mutually_exclusive_group()
    mode.add_argument("--boundary", dest="mode", action="store_const", const="boundary",
                      help="沿红线闭环后补拍内部（默认）")
    mode.add_argument("--rectangle", dest="mode", action="store_const", const="rectangle",
                      help="沿地图平移极限实拍四边，核实矩形后补拍内部")
    capture.set_defaults(mode="boundary")
    capture.add_argument("--interior-copy", action="store_true", help="红线模式完成时另存一张圈内裁图")
    capture.add_argument("--resume", type=Path, help="从含 partial.png 和 capture.json 的红线采集目录续扫")
    capture.add_argument("--viewport", type=float, nargs=4, default=DEFAULT_VIEW, metavar=("L", "T", "R", "B"))
    capture.add_argument("--max-moves", type=int, default=500)
    capture.add_argument("--max-megapixels", type=int, default=100)
    capture.add_argument("--focus-wait", type=float, default=45, help="游戏失去焦点时等待切回的秒数")
    repair = commands.add_parser("repair", help="重新拍摄已完成底图的一部分，另存修补结果")
    repair.add_argument("source", type=Path, help="含原始 map.png 和 capture.json 的成品目录")
    region = repair.add_mutually_exclusive_group(required=True)
    region.add_argument("--edited", type=Path, help="在完整地图或圈内图副本上擦成透明后的等尺寸 PNG")
    region.add_argument("--map-rect", type=int, nargs=4, metavar=("X", "Y", "W", "H"), help="完整 map.png 上的像素选框")
    region.add_argument("--rect", type=int, nargs=4, metavar=("X", "Y", "W", "H"), help="圈内图上的像素选框")
    repair.add_argument("--out", type=Path, default=MAPS, help="在此目录下另建修补结果目录")
    repair.add_argument("--max-moves", type=int, default=500)
    repair.add_argument("--interior-copy", action="store_true", help="在完整地图之外，同时另存圈内裁图")
    repair.add_argument("--focus-wait", type=float, default=45)
    preview = commands.add_parser("preview", help="仅取一张客户区地图截图供校准")
    preview.add_argument("--out", type=Path, default=ROOT / "cache" / "world_map" / "preview.png")
    maximum = commands.add_parser("maximum", help="放大到滑块最右端并截图")
    maximum.add_argument("--out", type=Path, default=ROOT / "cache/world_map/maximum.png")
    for name, help_message in (("legend", "点击冒险地图筛选按钮并截图"), ("inspect", "点击地图上的一个点位以查看详情并截图")):
        inspect = commands.add_parser(name, help=help_message)
        inspect.add_argument("--at", type=int, nargs=2, metavar=("X", "Y"), required=name == "inspect",
                             help="客户区像素坐标；legend 默认使用右侧筛选按钮")
        inspect.add_argument("--out", type=Path, default=ROOT / "cache" / "world_map" / f"{name}.png")
    annotate = commands.add_parser("annotate", help="在已有地图上重新识别点位")
    annotate.add_argument("directory", type=Path, help="含 map.png 的结果目录")
    annotate.add_argument("--catalog", type=Path, default=CATALOG)
    probe = commands.add_parser("inspect-template", help="在新帧上匹配图标后打开详情并保存证据")
    probe.add_argument("source", type=Path)
    probe.add_argument("--box", nargs=4, type=int, required=True, metavar=("X", "Y", "W", "H"))
    probe.add_argument("--out", type=Path, default=ROOT / "cache/world_map/probe")
    probe.add_argument("--maximum", action="store_true")
    learn = commands.add_parser("learn-node", help="从同机位的关、开截图及已确认详情校准传送点模板")
    learn.add_argument("off", type=Path)
    learn.add_argument("on", type=Path)
    learn.add_argument("detail", type=Path)
    learn.add_argument("--at", type=int, nargs=2, required=True)
    learn.add_argument("--catalog", type=Path, default=CATALOG)
    return p


def run(args):
    if args.command == "learn-node":
        from .node_filter import learn_from_files
        print(learn_from_files(args.off, args.on, args.detail, args.at, args.catalog))
        return 0
    if args.command == "inspect-template":
        from .probe import inspect_template
        return inspect_template(args.source, args.box, args.out, maximum=args.maximum)
    if args.command == "annotate":
        source = args.directory / "map.png"
        if not source.exists():
            source = args.directory / "partial.png"
        image = cv2.imdecode(np.fromfile(source, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
        if image is None:
            raise ValueError("map.png 无法解码。")
        if image.ndim != 3 or image.shape[2] not in (3, 4) or image.dtype != np.uint8:
            raise ValueError("map.png 必须为 8 位 RGB 或 RGBA 图像。")
        coverage = image[:, :, 3] != 0 if image.shape[2] == 4 else None
        save_annotations(np.ascontiguousarray(image[:, :, :3]), args.directory, args.catalog, coverage)
        return 0

    from .capture import GameMapWindow

    if args.command == "repair":
        from .landmark_filter import clean_filters
        from .legend import is_adventure_map
        from .node_filter import _close
        from .pan import detect_pan
        from .repair_files import read_repair, write_repair
        from .repair_scan import repair_pixels

        if args.max_moves < 1:
            raise ValueError("拖动上限必须为正整数。")
        selection = read_repair(args.source, edited=args.edited, rect=args.rect, map_rect=args.map_rect)
        if args.interior_copy and selection.crop is None:
            raise ValueError("--interior-copy 需要具有已闭合红线的底图。")
        viewport = Viewport(**selection.report["viewport"])
        known = (selection.reference[:, :, 3] == 255) & ~selection.target
        layers = {}
        with GameMapWindow(resume_seconds=args.focus_wait) as game:
            opening = game.frame()
            if list(opening.shape[:2][::-1]) != selection.report["client_size"]:
                raise ScanError("游戏客户区尺寸和原成品不一致，请恢复采图时的窗口大小。")
            if not is_adventure_map(opening):
                _close(game, opening)
            game.zoom_in()
            first = clean_filters(game, game.frame(), report=layers)
            game.park_cursor_for_map = True
            verify_clean_frame(first)
            pan = detect_pan(game, first, mask_factory=boundary_content_mask)
            repaired, stats = repair_pixels(game, game.frame(), viewport, pan, selection.reference,
                                            known, selection.target, max_moves=args.max_moves,
                                            verify_frame=verify_clean_frame)
        out = args.out / f"{datetime.now():%Y%m%d-%H%M%S}-repair-{uuid4().hex[:8]}"
        write_repair(selection, repaired, out, details=dict(stats, landmark_layers=layers), interior_copy=args.interior_copy)
        print(f"地图已保存到 {out.resolve() / 'map.png'}", flush=True)
        return 0

    if args.command in ("preview", "legend", "inspect", "maximum"):
        from src.config import make_bottom_left_black

        with GameMapWindow() as game:
            image = game.frame()
            if args.command == "maximum":
                from .legend import is_adventure_map
                from .zoom import require_maximum
                if not is_adventure_map(image):
                    raise ScanError("请先回到冒险地图。")
                image = game.zoom_in()
                require_maximum(image)
            elif args.command != "preview":
                h, w = image.shape[:2]
                point = tuple(args.at) if args.at else (round(w * 0.963), round(h * 0.57))
                game.click(point)
                image = game.frame()
        args.out.parent.mkdir(parents=True, exist_ok=True)
        write_png(args.out, make_bottom_left_black(image.copy()))
        print(args.out.resolve())
        return 0

    if min(args.max_moves, args.max_megapixels) < 1:
        raise ValueError("拖动上限和像素上限必须为正整数。")
    if args.mode == "rectangle" and (args.interior_copy or args.resume):
        raise ValueError("--interior-copy 和 --resume 用于已标记红线范围的 boundary 采集。")
    from .legend import is_adventure_map

    if args.refresh_legend and not args.landmarks:
        raise ValueError("刷新点位图例需同时指定 --landmarks。")
    previous_layers = None
    if args.resume:
        previous = json.loads((args.resume / "capture.json").read_text(encoding="utf-8"))
        if previous.get("scope") != "red_boundary" or previous.get("status") != "incomplete":
            raise ValueError("请选择未完成的红线采集目录。")
        # Captures made before the clean option always enabled the star layer.
        if previous.get("map_content", "landmarks") != ("landmarks" if args.landmarks else "clean"):
            raise ValueError("旧拼图与本次地标显隐设置不同，请选择同模式的目录续扫。")
        if not args.landmarks and previous.get("landmark_layers", {}).get("all_off") is not True:
            raise ValueError("旧拼图缺少筛选项全部关闭的记录，无法用于干净底图。")
        previous_layers = previous.get("landmark_layers", {}).get("visible", [])
    from contextlib import ExitStack

    from .pan import detect_pan
    from .zoom import require_maximum

    with GameMapWindow(resume_seconds=args.focus_wait) as game, ExitStack() as cleanup:
        opening = game.frame()
        if not is_adventure_map(opening):
            from .node_filter import _close
            opening = _close(game, opening)
        if args.landmarks and (args.refresh_legend or not any(args.catalog.glob("*/*.png"))):
            load_filter_pages(game, opening, args.catalog)
        game.zoom_in()
        first = game.frame()
        require_maximum(first)
        args.out.mkdir(parents=True, exist_ok=True)
        # Inherit the output folder's permissions. On Windows mkdtemp uses a
        # private ACL that can hide files created by an elevated game session.
        directory = args.out / f"{datetime.now():%Y%m%d-%H%M%S}-{uuid4().hex[:8]}"
        directory.mkdir()
        initial = {"status": "incomplete", "phase": "preparing", "mode": args.mode, "tiles": 0}
        write_json(directory / "capture.json", initial)
        def save_preparation_error(exc_type, exc, traceback):
            if exc_type is not None:
                write_json(directory / "capture.json", dict(initial, error=str(exc) or exc_type.__name__))
        cleanup.push(save_preparation_error)
        print(f"本次输出 {directory.resolve()}", flush=True)
        landmark_report = {}
        if args.landmarks:
            from .landmark_filter import visible_landmarks
            from .node_filter import visible_nodes
            first = cleanup.enter_context(visible_nodes(game, first, args.catalog, directory))
            first = cleanup.enter_context(visible_landmarks(game, first, args.catalog, kinds=previous_layers,
                                                           report=landmark_report))
        else:
            from .landmark_filter import clean_filters
            first = clean_filters(game, first, report=landmark_report)
        game.park_cursor_for_map = True
        cleanup.callback(setattr, game, "park_cursor_for_map", False)
        first = game.frame()
        verify_clean_frame(first)
        viewport = Viewport.from_fractions(first.shape, args.viewport)
        pan = detect_pan(game, first, mask_factory=boundary_content_mask)
        if args.mode == "rectangle":
            from .rectangle_scan import RectangleScan
            scan_type = RectangleScan
            verify_frame = verify_clean_frame
        else:
            from .boundary_scan import BoundaryScan
            scan_type = BoundaryScan
            verify_frame = require_maximum
        scan = scan_type(game, game.frame(), viewport, max_moves=args.max_moves,
                         max_pixels=args.max_megapixels * 1_000_000, pan=pan, verify_frame=verify_frame)
        error = None
        scan.landmark_layers = landmark_report
        initial.update(phase="capturing", landmark_layers=landmark_report)
        write_json(directory / "capture.json", initial)
        try:
            if args.resume:
                from .resume import resume_boundary
                resume_boundary(scan, args.resume)
            scan.run()
        except (RuntimeError, ValueError, OSError, cv2.error, KeyboardInterrupt) as exc:
            error = str(exc) or "用户中止"
            if not scan.positions:
                try:
                    scan.save_last_confirmed()
                except (RuntimeError, ValueError, OSError, cv2.error) as save_error:
                    error = f"{error}。保留起始帧失败：{save_error}"
        try:
            cleanup.close()
        except (RuntimeError, ValueError, OSError) as exc:
            error = "；".join(part for part in (error, f"恢复地图筛选设置失败：{exc}") if part)
    print("游戏采集阶段已结束，正在导出地图。", flush=True)
    complete = export(scan, directory, args.catalog, error=error, landmarks=args.landmarks,
                      interior_copy=args.interior_copy)
    if not complete:
        raise ScanError(error or "拼图覆盖不完整，详见 capture.json。")
    print(f"地图已保存到 {directory.resolve() / 'map.png'}")
    return 0


def main():
    try:
        return run(parser().parse_args())
    except (RuntimeError, ValueError, OSError, cv2.error) as exc:
        print(f"地图工具：{exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
