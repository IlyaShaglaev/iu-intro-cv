# -*- coding: utf-8 -*-
"""ДЗ: шаблон. Заполните TODO; команды и контракт — в README.md."""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np


def read_image(path):
    image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError('Не удалось прочитать изображение: ' + str(path))
    return image


def write_image(path, image):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(path.suffix, image)
    if not ok:
        raise ValueError('Ошибка кодирования: ' + str(path))
    encoded.tofile(path)


def normalize_points(points):
    """Нормализация Хартли: центроид 0, среднее расстояние sqrt(2)."""
    # центроид, масштаб, матрица T, преобразованные точки
    points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if len(points) < 1 or not np.isfinite(points).all():
        raise ValueError("Некорректные точки для нормализации")
    centroid = points.mean(axis=0)
    centered = points - centroid
    mean_distance = np.linalg.norm(centered, axis=1).mean()
    if mean_distance < 1e-12:
        raise ValueError("Вырожденный набор точек")
    scale = np.sqrt(2.0) / mean_distance
    T = np.array([[scale, 0, -scale * centroid[0]],
                  [0, scale, -scale * centroid[1]],
                  [0, 0, 1]], dtype=np.float64)
    normalized = project(points, T)
    return normalized, T


def dlt(src, dst):
    """Нормализованный DLT; H отображает src в dst, H[2,2]=1."""
    # A, SVD, денормализация; проверить ранг
    src = np.asarray(src, dtype=np.float64).reshape(-1, 2)
    dst = np.asarray(dst, dtype=np.float64).reshape(-1, 2)
    if src.shape != dst.shape or len(src) < 4:
        raise ValueError("Для DLT нужны минимум четыре парные точки")
    if not np.isfinite(src).all() or not np.isfinite(dst).all():
        raise ValueError("Координаты должны быть конечными")
    src_n, T_src = normalize_points(src)
    dst_n, T_dst = normalize_points(dst)
    x, y = src_n[:, 0], src_n[:, 1]
    u, v = dst_n[:, 0], dst_n[:, 1]
    zeros = np.zeros(len(src))
    ones = np.ones(len(src))
    A = np.empty((2 * len(src), 9), dtype=np.float64)
    A[0::2] = np.column_stack([-x, -y, -ones, zeros, zeros, zeros, u*x, u*y, u])
    A[1::2] = np.column_stack([zeros, zeros, zeros, -x, -y, -ones, v*x, v*y, v])
    _, singular, vt = np.linalg.svd(A, full_matrices=True)
    tol = (singular[0] if len(singular) else 0) * max(A.shape) * np.finfo(float).eps
    if np.count_nonzero(singular > tol) < 8:
        raise ValueError("Вырожденная конфигурация точек для DLT")
    Hn = vt[-1].reshape(3, 3)
    H = np.linalg.inv(T_dst) @ Hn @ T_src
    if abs(H[2, 2]) < 1e-12:
        norm = np.linalg.norm(H)
        if norm < 1e-12:
            raise ValueError("Не удалось восстановить гомографию")
        H /= norm
        if H[2, 2] < 0:
            H *= -1
    else:
        H /= H[2, 2]
    if not np.isfinite(H).all():
        raise ValueError("Получена некорректная гомография")
    return H



def project(points, H):
    points = np.asarray(points, np.float64).reshape(-1, 2)
    q = np.column_stack([points, np.ones(len(points))]) @ np.asarray(H).T
    valid = np.abs(q[:, 2]) > 1e-12
    out = np.full((len(points), 2), np.inf)
    out[valid] = q[valid, :2] / q[valid, 2:3]
    return out


def ransac_homography(src, dst, threshold=3.0, iterations=500, seed=0):
    """Свой цикл RANSAC, свой DLT, маска инлаеров в исходном порядке."""
    # выборка 4, ошибка репроекции, лучшая маска, уточнение
    src = np.asarray(src, dtype=np.float64).reshape(-1, 2)
    dst = np.asarray(dst, dtype=np.float64).reshape(-1, 2)
    if src.shape != dst.shape or len(src) < 4:
        raise ValueError("RANSAC требует минимум четыре пары")
    if threshold <= 0 or iterations < 1:
        raise ValueError("Некорректные параметры RANSAC")
    rng = np.random.default_rng(seed)
    best_mask = np.zeros(len(src), dtype=bool)
    best_error = np.inf
    for _ in range(int(iterations)):
        ids = rng.choice(len(src), 4, replace=False)
        try:
            H = dlt(src[ids], dst[ids])
        except (ValueError, np.linalg.LinAlgError):
            continue
        projected = project(src, H)
        errors = np.linalg.norm(projected - dst, axis=1)
        mask = np.isfinite(errors) & (errors < threshold)
        n = int(mask.sum())
        mean_error = float(errors[mask].mean()) if n else np.inf
        if n > int(best_mask.sum()) or (n == int(best_mask.sum()) and mean_error < best_error):
            best_mask, best_error = mask, mean_error
    if best_mask.sum() < 4:
        raise ValueError("RANSAC не нашёл согласованную гомографию")

    for _ in range(3):
        H = dlt(src[best_mask], dst[best_mask])
        errors = np.linalg.norm(project(src, H) - dst, axis=1)
        refined = np.isfinite(errors) & (errors < threshold)
        if refined.sum() < 4:
            break
        if np.array_equal(refined, best_mask):
            best_mask = refined
            break
        best_mask = refined
    H = dlt(src[best_mask], dst[best_mask])
    return H, best_mask


def match_points(image1, image2, detector='sift', ratio=0.75):
    """SIFT/ORB и ratio test; вернуть две согласованные Nx2 матрицы."""
    # детектор, подходящая норма, knnMatch и ratio test
    detector = detector.lower()
    if detector == 'sift':
        if not hasattr(cv2, "SIFT_create"):
            raise ValueError("В этой сборке OpenCV нет SIFT")
        extractor = cv2.SIFT_create()
        norm = cv2.NORM_L2
    elif detector == 'orb':
        extractor = cv2.ORB_create(nfeatures=3000)
        norm = cv2.NORM_HAMMING
    else:
        raise ValueError("Детектор должен быть sift или orb")
    gray1 = cv2.cvtColor(image1, cv2.COLOR_BGR2GRAY) if image1.ndim == 3 else image1
    gray2 = cv2.cvtColor(image2, cv2.COLOR_BGR2GRAY) if image2.ndim == 3 else image2
    kp1, des1 = extractor.detectAndCompute(gray1, None)
    kp2, des2 = extractor.detectAndCompute(gray2, None)
    if des1 is None or des2 is None or len(kp1) < 4 or len(kp2) < 4:
        raise ValueError("Недостаточно признаков для сопоставления")
    pairs = cv2.BFMatcher(norm).knnMatch(des1, des2, k=2)
    good = [m for pair in pairs if len(pair) == 2
            for m, n in [pair] if m.distance < ratio * n.distance]
    if len(good) < 4:
        raise ValueError("После ratio test осталось меньше четырёх соответствий")
    pts1 = np.float64([kp1[m.queryIdx].pt for m in good])
    pts2 = np.float64([kp2[m.trainIdx].pt for m in good])
    return pts1, pts2


def image_corners(image):
    h, w = image.shape[:2]
    return np.float64([[0, 0], [w-1, 0], [w-1, h-1], [0, h-1]])


def feather_blend(images, transforms):
    """H_i: кадр i → система первого кадра; чёрный цвет не означает пустоту."""
    # общий холст, сдвиг, маски покрытия и взвешенная сумма
    if not images or len(images) != len(transforms):
        raise ValueError("Число изображений и преобразований должно совпадать")
    warped_corners = []
    for image, H in zip(images, transforms):
        if image is None or image.size == 0:
            raise ValueError("Пустое изображение")
        warped_corners.append(project(image_corners(image), H))
    all_corners = np.vstack(warped_corners)
    if not np.isfinite(all_corners).all():
        raise ValueError("Некорректные преобразованные границы")
    xmin, ymin = np.floor(all_corners.min(axis=0)).astype(int)
    xmax, ymax = np.ceil(all_corners.max(axis=0)).astype(int)
    width, height = xmax - xmin + 1, ymax - ymin + 1
    if width <= 0 or height <= 0 or width * height > 200_000_000:
        raise ValueError("Недопустимый размер холста")
    shift = np.array([[1., 0., -xmin], [0., 1., -ymin], [0., 0., 1.]])
    acc = np.zeros((height, width, 3), dtype=np.float64)
    weights = np.zeros((height, width), dtype=np.float64)
    for image, H in zip(images, transforms):
        h, w = image.shape[:2]
        M = shift @ np.asarray(H, dtype=np.float64)
        warped = cv2.warpPerspective(image, M, (width, height))
        source_mask = np.ones((h, w), dtype=np.uint8)
        mask = cv2.warpPerspective(source_mask, M, (width, height),
                                   flags=cv2.INTER_NEAREST).astype(np.uint8)

        padded = cv2.copyMakeBorder(mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
        distance = cv2.distanceTransform(padded, cv2.DIST_L2, 3)[1:-1, 1:-1]
        weight = distance * (mask > 0)
        acc += warped.astype(np.float64) * weight[:, :, None]
        weights += weight
    result = np.zeros_like(acc, dtype=np.uint8)
    covered = weights > 1e-12
    result[covered] = np.clip(acc[covered] / weights[covered, None], 0, 255).astype(np.uint8)
    return result, shift


def smooth_homography(previous, current, corners, alpha=0.4):
    """EMA проекций углов: alpha=1 означает текущий кадр без сглаживания."""
    # сгладить углы, затем восстановить H своим DLT
    current = np.asarray(current, dtype=np.float64)
    corners = np.asarray(corners, dtype=np.float64).reshape(-1, 2)
    if not 0 < alpha <= 1:
        raise ValueError("alpha должен быть в интервале (0, 1]")
    current_points = project(corners, current)
    if previous is None or alpha == 1:
        return current.copy()
    previous_points = project(corners, np.asarray(previous, dtype=np.float64))
    if not np.isfinite(previous_points).all() or not np.isfinite(current_points).all():
        return current.copy()
    smoothed = (1.0 - alpha) * previous_points + alpha * current_points
    return dlt(corners, smoothed)


def overlay(frame, texture, H, opacity=0.8):
    """H переводит углы texture в координаты кадра."""
    # варп текстуры и отдельной маски, альфа-композитинг
    if not 0 <= opacity <= 1:
        raise ValueError("opacity должен быть в интервале [0, 1]")
    h, w = frame.shape[:2]
    th, tw = texture.shape[:2]
    warped = cv2.warpPerspective(texture, np.asarray(H, dtype=np.float64), (w, h))
    source_mask = np.ones((th, tw), dtype=np.uint8)
    mask = cv2.warpPerspective(source_mask, np.asarray(H, dtype=np.float64),
                               (w, h), flags=cv2.INTER_NEAREST).astype(bool)
    out = frame.astype(np.float32)
    out[mask] = (1.0 - opacity) * out[mask] + opacity * warped[mask].astype(np.float32)
    return np.clip(out, 0, 255).astype(frame.dtype)



def stitch(images, detector='sift', ratio=0.75, seed=0):
    transforms, reports = [np.eye(3)], []
    for i in range(1, len(images)):
        a, b = match_points(images[i], images[i-1], detector, ratio)
        H, mask = ransac_homography(a, b, seed=seed)
        transforms.append(transforms[-1] @ H)
        error = np.linalg.norm(project(a[mask], H) - b[mask], axis=1).mean()
        reports.append(dict(pair=[i, i-1], matches=len(a), inlier_ratio=float(mask.mean()),
                            reprojection_px=float(error)))
    panorama, _ = feather_blend(images, transforms)
    return panorama, reports


def ar_video(reference, texture, source, output=None, detector='sift', alpha=0.4, display=False):
    source = int(source) if str(source).isdigit() else str(source)
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise ValueError('Не удалось открыть видео/камеру')
    writer, previous, count, tracked = None, None, 0, 0
    started = time.perf_counter()
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            count += 1
            try:
                a, b = match_points(reference, frame, detector)
                H, _ = ransac_homography(a, b, iterations=150)
                previous = smooth_homography(previous, H, image_corners(reference), alpha)
                # Текстура масштабируется в размер опорного изображения.
                tex = cv2.resize(texture, (reference.shape[1], reference.shape[0]))
                frame = overlay(frame, tex, previous)
                tracked += 1
            except ValueError:
                previous = None  # При потере цели старую H не рисуем.
            if output:
                if writer is None:
                    Path(output).parent.mkdir(parents=True, exist_ok=True)
                    fps = cap.get(cv2.CAP_PROP_FPS) or 15
                    writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*'mp4v'),
                                             fps, (frame.shape[1], frame.shape[0]))
                    if not writer.isOpened():
                        raise ValueError('Не удалось открыть выходное видео')
                writer.write(frame)
            if display:
                cv2.imshow('AR: Esc = выход', frame)
                if cv2.waitKey(1) == 27:
                    break
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if display:
            cv2.destroyAllWindows()
    elapsed = time.perf_counter() - started
    if not count:
        raise ValueError('Видео не содержит кадров')
    return dict(frames=count, tracked=tracked, fps=count / elapsed)


def main():
    parser = argparse.ArgumentParser(description='HW3: панорама и AR')
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('panorama')
    p.add_argument('images', nargs='+')
    p.add_argument('-o', '--output', required=True)
    p.add_argument('--detector', choices=['sift', 'orb'], default='sift')
    p.add_argument('--seed', type=int, default=0)
    p = sub.add_parser('dlt-check')
    p.add_argument('correspondences', help='JSON: src, dst (точные пары)')
    p = sub.add_parser('ar')
    p.add_argument('reference')
    p.add_argument('texture')
    p.add_argument('--source', required=True)
    p.add_argument('-o', '--output')
    p.add_argument('--alpha', type=float, default=0.4)
    p.add_argument('--display', action='store_true')
    args = parser.parse_args()
    if args.command == 'panorama':
        image, report = stitch([read_image(p) for p in args.images], args.detector, seed=args.seed)
        write_image(args.output, image)
        result = dict(shape=list(image.shape), pairs=report)
    elif args.command == 'dlt-check':
        data = json.loads(Path(args.correspondences).read_text(encoding='utf-8'))
        src, dst = np.float64(data['src']), np.float64(data['dst'])
        mine = dlt(src, dst)
        library, _ = cv2.findHomography(src, dst, method=0)
        delta = float(np.linalg.norm(mine / mine[2, 2] - library / library[2, 2]))
        result = dict(frobenius=delta, passed=delta < 1e-6)
    else:
        result = ar_video(read_image(args.reference), read_image(args.texture), args.source,
                          args.output, alpha=args.alpha, display=args.display)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))


if __name__ == '__main__':
    main()
