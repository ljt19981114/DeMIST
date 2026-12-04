import numpy as np
import pandas as pd
import os
import shutil

from preprocessing.process_terra import _format_lat_dir, _format_lon_tag, _infer_prefix


def _grid_indices_pairs(coords):
    cols = []
    for lat, lon in coords:
        lat_idx = int(round(lat + 89.5))  # 0..179
        lon_idx = int(round(lon + 179.5))  # 0..359
        cols.append(lat_idx * 360 + lon_idx)
    return cols


def _sample_china_centers(num_points=100, seed=0,
                          lat_min=23.5, lat_max=41.5,
                          lon_min=99.5, lon_max=120.5):
    # 1-degree grid centers are at .5
    lat_centers = np.arange(lat_min, lat_max + 1e-6, 1.0)
    lon_centers = np.arange(lon_min, lon_max + 1e-6, 1.0)
    coords = [(lat, lon) for lat in lat_centers for lon in lon_centers]
    if num_points > len(coords):
        raise ValueError(f"Requested {num_points} points but only {len(coords)} available.")
    rng = np.random.RandomState(seed)
    idx = rng.choice(len(coords), size=num_points, replace=False)
    sampled = [coords[i] for i in idx]
    sampled = sorted(sampled, key=lambda x: (x[0], x[1]))
    return sampled


def load_terra_china_random(
    path="datasets/terra/wind_daily_1degree.csv",
    num_points=100,
    seed=0,
    lat_min=23.5,
    lat_max=41.5,
    lon_min=99.5,
    lon_max=120.5,
    subset_csv_path="datasets/terra/wind_daily_1degree_china_random_100.csv",
    reuse_subset=False,
):
    sampled = _sample_china_centers(
        num_points=num_points,
        seed=seed,
        lat_min=lat_min,
        lat_max=lat_max,
        lon_min=lon_min,
        lon_max=lon_max,
    )
    lat_centers = np.array([p[0] for p in sampled])
    lon_centers = np.array([p[1] for p in sampled])
    cols = _grid_indices_pairs(sampled)

    if reuse_subset and subset_csv_path and os.path.exists(subset_csv_path):
        df = pd.read_csv(subset_csv_path, header=0)
    else:
        df = pd.read_csv(path, usecols=cols, header=0)
        if subset_csv_path:
            os.makedirs(os.path.dirname(subset_csv_path) or ".", exist_ok=True)
            df.to_csv(subset_csv_path, index=False, header=False)

    return df.values, lat_centers, lon_centers


def load_terra_china_random_data(
    path="datasets/terra/wind_daily_1degree.csv",
    num_points=100,
    seed=0,
    lat_min=23.5,
    lat_max=41.5,
    lon_min=99.5,
    lon_max=120.5,
    adjacency_thr=0.5,
    subset_csv_path="datasets/terra/wind_daily_1degree_china_random_100.csv",
    reuse_subset=True,
):
    data, lat_centers, lon_centers = load_terra_china_random(
        path=path,
        num_points=num_points,
        seed=seed,
        lat_min=lat_min,
        lat_max=lat_max,
        lon_min=lon_min,
        lon_max=lon_max,
        subset_csv_path=subset_csv_path,
        reuse_subset=reuse_subset,
    )
    coords = np.stack([lat_centers, lon_centers], axis=1).astype(np.float32)
    from preprocessing.process_tool import geographical_distance, thresholded_gaussian_kernel
    dist_map = geographical_distance(coords, to_rad=True)
    theta = np.std(dist_map)
    adj = thresholded_gaussian_kernel(dist_map, theta=theta, threshold=adjacency_thr)
    X = data.transpose()
    return adj, X


def _china_random_coords(num_points=100, seed=0,
                         lat_min=23.5, lat_max=41.5,
                         lon_min=99.5, lon_max=120.5):
    return _sample_china_centers(
        num_points=num_points,
        seed=seed,
        lat_min=lat_min,
        lat_max=lat_max,
        lon_min=lon_min,
        lon_max=lon_max,
    )


def get_terra_china_random_image_paths(
    img_root="datasets/terra/img_relief",
    num_points=100,
    seed=0,
    lat_min=23.5,
    lat_max=41.5,
    lon_min=99.5,
    lon_max=120.5,
    zero_lon_as_w=True,
):
    coords = _china_random_coords(num_points, seed, lat_min, lat_max, lon_min, lon_max)
    prefix = _infer_prefix(img_root)
    paths = []
    missing = []
    for lat, lon in coords:
        center_lat = lat
        center_lon = lon
        corner_lat = lat + 0.5
        corner_lon = lon + 0.5
        lat_dir_center = _format_lat_dir(center_lat)
        lat_dir_corner = _format_lat_dir(corner_lat)
        lon_tag_center = _format_lon_tag(center_lon, zero_as_w=zero_lon_as_w)
        lon_tag_corner = _format_lon_tag(corner_lon, zero_as_w=zero_lon_as_w)
        lat_root = "N" if corner_lat >= 0 else "S"
        candidates = [lon_tag_corner]
        if int(round(corner_lon)) == 0:
            candidates = ["0W", "0E"] if zero_lon_as_w else ["0E", "0W"]
        found = False
        # Try flat folder with center naming
        fname = f"{prefix}_{lat_dir_center}_{lon_tag_center}.png"
        flat_center_path = os.path.join(img_root, fname)
        if os.path.exists(flat_center_path):
            paths.append(flat_center_path)
            found = True
        # Try flat folder with corner naming
        if not found:
            fname = f"{prefix}_{lat_dir_corner}_{lon_tag_corner}.png"
            flat_corner_path = os.path.join(img_root, fname)
            if os.path.exists(flat_corner_path):
                paths.append(flat_corner_path)
                found = True
        # Try nested layout with corner naming
        if not found:
            for tag in candidates:
                fname = f"{prefix}_{lat_dir_corner}_{tag}.png"
                nested_path = os.path.join(img_root, lat_root, lat_dir_corner, fname)
                if os.path.exists(nested_path):
                    paths.append(nested_path)
                    found = True
                    break
        if not found:
            missing.append(os.path.join(img_root, f"{prefix}_{lat_dir_center}_{lon_tag_center}.png"))
    return paths, missing


def get_terra_china_random_llm_paths(
    text_root="datasets/terra/llm_text",
    num_points=100,
    seed=0,
    lat_min=23.5,
    lat_max=41.5,
    lon_min=99.5,
    lon_max=120.5,
    zero_lon_as_w=True,
):
    coords = _china_random_coords(num_points, seed, lat_min, lat_max, lon_min, lon_max)
    paths = []
    missing = []
    for lat, lon in coords:
        corner_lat = lat + 0.5
        corner_lon = lon + 0.5
        lat_dir = _format_lat_dir(corner_lat)
        lon_tag = _format_lon_tag(corner_lon, zero_as_w=zero_lon_as_w)
        candidates = [lon_tag]
        if int(round(corner_lon)) == 0:
            candidates = ["0W", "0E"] if zero_lon_as_w else ["0E", "0W"]
        found = False
        for tag in candidates:
            fname = f"llm_{lat_dir}_{tag}.txt"
            full_path = os.path.join(text_root, fname)
            if os.path.exists(full_path):
                paths.append(full_path)
                found = True
                break
        if not found:
            missing.append(os.path.join(text_root, f"llm_{lat_dir}_{candidates[0]}.txt"))
    return paths, missing


def export_terra_china_random_llm_texts(
    out_dir="datasets/terra/llm_text_china_random_100",
    text_root="datasets/terra/llm_text",
    num_points=100,
    seed=0,
    lat_min=23.5,
    lat_max=41.5,
    lon_min=99.5,
    lon_max=120.5,
    zero_lon_as_w=True,
    extract_generated=True,
):
    paths, missing = get_terra_china_random_llm_paths(
        text_root=text_root,
        num_points=num_points,
        seed=seed,
        lat_min=lat_min,
        lat_max=lat_max,
        lon_min=lon_min,
        lon_max=lon_max,
        zero_lon_as_w=zero_lon_as_w,
    )
    os.makedirs(out_dir, exist_ok=True)
    for p in paths:
        with open(p, "r", encoding="utf-8") as f:
            text = f.read()
        if extract_generated and "Generated:" in text:
            text = text.split("Generated:", 1)[-1].strip()
        out_path = os.path.join(out_dir, os.path.basename(p))
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(text)
    return len(paths), len(missing)


def export_terra_china_random_images(
    out_dir="datasets/terra/relief_china_random_100",
    img_root="datasets/terra/img_relief",
    num_points=100,
    seed=0,
    lat_min=23.5,
    lat_max=41.5,
    lon_min=99.5,
    lon_max=120.5,
    zero_lon_as_w=True,
):
    paths, missing = get_terra_china_random_image_paths(
        img_root=img_root,
        num_points=num_points,
        seed=seed,
        lat_min=lat_min,
        lat_max=lat_max,
        lon_min=lon_min,
        lon_max=lon_max,
        zero_lon_as_w=zero_lon_as_w,
    )
    os.makedirs(out_dir, exist_ok=True)
    for p in paths:
        shutil.copy2(p, os.path.join(out_dir, os.path.basename(p)))
    return len(paths), len(missing)


if __name__ == "__main__":
    # data, lats, lons = load_terra_china_random()
    # print("data shape:", data.shape)
    # print("num points:", len(lats))
    # print("first 5 coords:", list(zip(lats[:5], lons[:5])))

    img_count, img_missing = export_terra_china_random_images()
    print(f"exported images: {img_count}, missing: {img_missing}")

    # txt_count, txt_missing = export_terra_china_random_llm_texts()
    # print(f"exported texts: {txt_count}, missing: {txt_missing}")
