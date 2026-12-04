import numpy as np
import pandas as pd
import os
import shutil
from PIL import Image
import os


def _grid_indices(lat_centers, lon_centers):
    cols = []
    for lat in lat_centers:
        lat_idx = int(round(lat + 89.5))  # 0..179
        for lon in lon_centers:
            lon_idx = int(round(lon + 179.5))  # 0..359
            cols.append(lat_idx * 360 + lon_idx)
    return cols


def load_terra_uk_10x10(path="datasets/terra/wind_daily_1degree.csv",
                        lat_start=50.5, lat_end=59.5,
                        lon_start=-8.5, lon_end=0.5,
                        subset_csv_path="datasets/terra/wind_daily_1degree_uk10x10.csv",
                        reuse_subset=True):
    """
    Load a 10x10 UK window from the Terra wind dataset.
    Grid centers are assumed at lat/lon: -89.5..89.5, -179.5..179.5.
    Columns are ordered row-major: south->north (lat), west->east (lon).
    """
    lat_centers = np.arange(lat_start, lat_end + 1e-6, 1.0)
    lon_centers = np.arange(lon_start, lon_end + 1e-6, 1.0)
    if len(lat_centers) != 10 or len(lon_centers) != 10:
        raise ValueError(f"Expected 10x10 centers, got {len(lat_centers)}x{len(lon_centers)}")

    cols = _grid_indices(lat_centers, lon_centers)
    if reuse_subset and subset_csv_path and os.path.exists(subset_csv_path):
        df = pd.read_csv(subset_csv_path, header=0)
    else:
        df = pd.read_csv(path, usecols=cols, header=0)
        if subset_csv_path:
            os.makedirs(os.path.dirname(subset_csv_path) or ".", exist_ok=True)
            df.to_csv(subset_csv_path, index=False, header=False)
    return df.values, lat_centers, lon_centers


def _terra_grid_centers(lat_centers, lon_centers):
    coords = []
    for lat in lat_centers:
        for lon in lon_centers:
            coords.append([lat, lon])
    return np.array(coords, dtype=np.float32)


def load_terra_uk_10x10_data(path="datasets/terra/wind_daily_1degree.csv",
                             lat_start=50.5, lat_end=59.5,
                             lon_start=-8.5, lon_end=0.5,
                             adjacency_thr=0.5,
                             subset_csv_path="datasets/terra/wind_daily_1degree_uk10x10.csv",
                             reuse_subset=True):
    """
    Load UK 10x10 Terra time series and compute adjacency.
    Returns (adj, X) where X is (num_nodes, num_timesteps).
    """
    data, lat_centers, lon_centers = load_terra_uk_10x10(
        path=path,
        lat_start=lat_start, lat_end=lat_end,
        lon_start=lon_start, lon_end=lon_end,
        subset_csv_path=subset_csv_path,
        reuse_subset=reuse_subset,
    )
    coords = _terra_grid_centers(lat_centers, lon_centers)
    from preprocessing.process_tool import geographical_distance, thresholded_gaussian_kernel
    dist_map = geographical_distance(coords, to_rad=True)
    theta = np.std(dist_map)
    adj = thresholded_gaussian_kernel(dist_map, theta=theta, threshold=adjacency_thr)
    X = data.transpose()
    return adj, X


def _format_lat_dir(lat_deg):
    lat_deg = int(round(lat_deg))
    if lat_deg >= 0:
        return f"{lat_deg}N"
    return f"{abs(lat_deg)}S"


def _format_lon_tag(lon_deg, zero_as_w=False):
    lon_deg = int(round(lon_deg))
    if lon_deg == 0 and zero_as_w:
        return "0W"
    if lon_deg >= 0:
        return f"{lon_deg}E"
    return f"{abs(lon_deg)}W"

def _infer_prefix(img_root):
    base = os.path.basename(img_root)
    if base.startswith("img_"):
        return base[len("img_"):]
    if base.startswith("relief"):
        return "relief"
    return base


def get_terra_uk_10x10_image_paths(img_root="datasets/terra/img_relief",
                                   lat_start=50.5, lat_end=59.5,
                                   lon_start=-8.5, lon_end=0.5,
                                   zero_lon_as_w=True):
    """
    Return image paths for the UK 10x10 window.
    Images are named: relief_{lat_dir}_{lon_tag}.png, stored under N/S/{lat_dir}/.
    Each image is assumed to correspond to the 1-degree cell whose upper-right corner is
    at integer lat/lon. For a grid center (lat, lon), the upper-right corner is (lat+0.5, lon+0.5).
    """
    lat_centers = np.arange(lat_start, lat_end + 1e-6, 1.0)
    lon_centers = np.arange(lon_start, lon_end + 1e-6, 1.0)
    if len(lat_centers) != 10 or len(lon_centers) != 10:
        raise ValueError(f"Expected 10x10 centers, got {len(lat_centers)}x{len(lon_centers)}")

    paths = []
    missing = []
    prefix = _infer_prefix(img_root)
    for lat in lat_centers:
        center_lat = lat
        corner_lat = lat + 0.5
        lat_dir_center = _format_lat_dir(center_lat)
        lat_dir_corner = _format_lat_dir(corner_lat)
        lat_root = "N" if corner_lat >= 0 else "S"
        for lon in lon_centers:
            center_lon = lon
            corner_lon = lon + 0.5
            lon_tag_center = _format_lon_tag(center_lon, zero_as_w=zero_lon_as_w)
            lon_tag_corner = _format_lon_tag(corner_lon, zero_as_w=zero_lon_as_w)
            candidates = [lon_tag_corner]
            if int(round(corner_lon)) == 0:
                candidates = ["0W", "0E"] if zero_lon_as_w else ["0E", "0W"]
            found = False
            # Try flat folder with center naming: relief_53N_4W.png
            for tag in [lon_tag_center]:
                fname = f"{prefix}_{lat_dir_center}_{tag}.png"
                full_path = f"{img_root}/{fname}"
                if os.path.exists(full_path):
                    paths.append(full_path)
                    found = True
                    break
            # Try flat folder with corner naming
            if not found:
                for tag in [lon_tag_corner]:
                    fname = f"{prefix}_{lat_dir_corner}_{tag}.png"
                    full_path = f"{img_root}/{fname}"
                    if os.path.exists(full_path):
                        paths.append(full_path)
                        found = True
                        break
            # Try nested layout with corner naming
            if not found:
                for tag in candidates:
                    fname = f"{prefix}_{lat_dir_corner}_{tag}.png"
                    full_path = f"{img_root}/{lat_root}/{lat_dir_corner}/{fname}"
                    if os.path.exists(full_path):
                        paths.append(full_path)
                        found = True
                        break
            if not found:
                missing.append(f"{img_root}/{prefix}_{lat_dir_center}_{lon_tag_center}.png")

    return paths, missing


def export_terra_uk_10x10_images(out_dir="datasets/terra/img_relief_uk_10x10",
                                 img_root="datasets/terra/img_relief",
                                 lat_start=50.5, lat_end=59.5,
                                 lon_start=-8.5, lon_end=0.5,
                                 zero_lon_as_w=True):
    """
    Copy the UK 10x10 image tiles into a new folder.
    Returns (num_copied, num_missing).
    """
    paths, missing = get_terra_uk_10x10_image_paths(
        img_root=img_root,
        lat_start=lat_start, lat_end=lat_end,
        lon_start=lon_start, lon_end=lon_end,
        zero_lon_as_w=zero_lon_as_w,
    )
    os.makedirs(out_dir, exist_ok=True)
    for p in paths:
        shutil.copy2(p, os.path.join(out_dir, os.path.basename(p)))
    return len(paths), len(missing)


def get_terra_uk_10x10_llm_paths(text_root="datasets/terra/llm_text",
                                 lat_start=50.5, lat_end=59.5,
                                 lon_start=-8.5, lon_end=0.5,
                                 zero_lon_as_w=True):
    """
    Return LLM text paths for the UK 10x10 window.
    Files are named: llm_{lat_dir}_{lon_tag}.txt.
    Each file is assumed to correspond to the 1-degree cell whose upper-right corner is
    at integer lat/lon. For a grid center (lat, lon), the upper-right corner is (lat+0.5, lon+0.5).
    """
    lat_centers = np.arange(lat_start, lat_end + 1e-6, 1.0)
    lon_centers = np.arange(lon_start, lon_end + 1e-6, 1.0)
    if len(lat_centers) != 10 or len(lon_centers) != 10:
        raise ValueError(f"Expected 10x10 centers, got {len(lat_centers)}x{len(lon_centers)}")

    paths = []
    missing = []
    for lat in lat_centers:
        corner_lat = lat + 0.5
        lat_dir = _format_lat_dir(corner_lat)
        for lon in lon_centers:
            corner_lon = lon + 0.5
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


def export_terra_uk_10x10_llm_texts(out_dir="datasets/terra/llm_text_uk_10x10",
                                    text_root="datasets/terra/llm_text",
                                    extract_generated=True,
                                    lat_start=50.5, lat_end=59.5,
                                    lon_start=-8.5, lon_end=0.5,
                                    zero_lon_as_w=True):
    """
    Copy the UK 10x10 LLM text tiles into a new folder.
    If extract_generated=True, write only the content after "Generated:".
    Returns (num_copied, num_missing).
    """
    paths, missing = get_terra_uk_10x10_llm_paths(
        text_root=text_root,
        lat_start=lat_start, lat_end=lat_end,
        lon_start=lon_start, lon_end=lon_end,
        zero_lon_as_w=zero_lon_as_w,
    )
    os.makedirs(out_dir, exist_ok=True)
    for p in paths:
        out_path = os.path.join(out_dir, os.path.basename(p))
        if not extract_generated:
            shutil.copy2(p, out_path)
            continue
        with open(p, "r", encoding="utf-8") as f:
            content = f.read()
        marker = "Generated:"
        idx = content.find(marker)
        if idx == -1:
            extracted = content.strip()
        else:
            extracted = content[idx + len(marker):].lstrip()
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(extracted)
    return len(paths), len(missing)


def stitch_terra_uk_10x10_images(output_path="datasets/terra/uk_10x10_mosaic.png",
                                 img_root="datasets/terra/img_relief",
                                 lat_start=50.5, lat_end=59.5,
                                 lon_start=-8.5, lon_end=0.5,
                                 zero_lon_as_w=True,
                                 north_on_top=True):
    """
    Stitch the UK 10x10 tiles into a single mosaic image.
    north_on_top=True will place higher latitudes at the top of the mosaic.
    """
    lat_centers = np.arange(lat_start, lat_end + 1e-6, 1.0)
    lon_centers = np.arange(lon_start, lon_end + 1e-6, 1.0)
    if len(lat_centers) != 10 or len(lon_centers) != 10:
        raise ValueError(f"Expected 10x10 centers, got {len(lat_centers)}x{len(lon_centers)}")

    # Determine tile size from first available image
    paths, _ = get_terra_uk_10x10_image_paths(
        img_root=img_root,
        lat_start=lat_start, lat_end=lat_end,
        lon_start=lon_start, lon_end=lon_end,
        zero_lon_as_w=zero_lon_as_w,
    )
    if not paths:
        raise FileNotFoundError("No tiles found to stitch. Check img_root and coordinate mapping.")

    sample = Image.open(paths[0])
    tile_w, tile_h = sample.size
    sample.close()

    mosaic = Image.new("RGB", (tile_w * 10, tile_h * 10), color=(0, 0, 0))

    lat_iter = lat_centers[::-1] if north_on_top else lat_centers
    prefix = _infer_prefix(img_root)
    for row, lat in enumerate(lat_iter):
        corner_lat = lat + 0.5
        lat_dir = _format_lat_dir(corner_lat)
        lat_root = "N" if corner_lat >= 0 else "S"
        for col, lon in enumerate(lon_centers):
            corner_lon = lon + 0.5
            lon_tag = _format_lon_tag(corner_lon, zero_as_w=zero_lon_as_w)
            candidates = [lon_tag]
            if int(round(corner_lon)) == 0:
                candidates = ["0W", "0E"] if zero_lon_as_w else ["0E", "0W"]

            tile_path = None
            for tag in candidates:
                fname = f"{prefix}_{lat_dir}_{tag}.png"
                full_path = f"{img_root}/{lat_root}/{lat_dir}/{fname}"
                if os.path.exists(full_path):
                    tile_path = full_path
                    break

            if tile_path is None:
                continue

            tile = Image.open(tile_path)
            if tile.size != (tile_w, tile_h):
                tile = tile.resize((tile_w, tile_h), resample=Image.BILINEAR)
            mosaic.paste(tile, (col * tile_w, row * tile_h))
            tile.close()

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    mosaic.save(output_path)
    return output_path


def process_terra_image_root(img_root,
                             out_dir=None,
                             mosaic_path=None,
                             llm_text_root=None,
                             llm_out_dir=None,
                             llm_extract_generated=True,
                             lat_start=50.5, lat_end=59.5,
                             lon_start=-8.5, lon_end=0.5,
                             zero_lon_as_w=True,
                             north_on_top=True):
    """
    Run export + stitch for a given image root (e.g., img_relief or img_satellite).
    """
    prefix = _infer_prefix(img_root)
    if out_dir is None:
        out_dir = f"datasets/terra/{prefix}_uk_10x10"
    if mosaic_path is None:
        mosaic_path = f"datasets/terra/{prefix}_uk_10x10_mosaic.png"
    if llm_text_root is None:
        llm_text_root = "datasets/terra/llm_text"
    if llm_out_dir is None:
        llm_out_dir = "datasets/terra/llm_text_uk_10x10"

    copied, missing = export_terra_uk_10x10_images(
        out_dir=out_dir,
        img_root=img_root,
        lat_start=lat_start, lat_end=lat_end,
        lon_start=lon_start, lon_end=lon_end,
        zero_lon_as_w=zero_lon_as_w,
    )

    mosaic = stitch_terra_uk_10x10_images(
        output_path=mosaic_path,
        img_root=img_root,
        lat_start=lat_start, lat_end=lat_end,
        lon_start=lon_start, lon_end=lon_end,
        zero_lon_as_w=zero_lon_as_w,
        north_on_top=north_on_top,
    )
    llm_copied, llm_missing = export_terra_uk_10x10_llm_texts(
        out_dir=llm_out_dir,
        text_root=llm_text_root,
        extract_generated=llm_extract_generated,
        lat_start=lat_start, lat_end=lat_end,
        lon_start=lon_start, lon_end=lon_end,
        zero_lon_as_w=zero_lon_as_w,
    )
    return copied, missing, mosaic, llm_copied, llm_missing


if __name__ == "__main__":
    data, lat_centers, lon_centers = load_terra_uk_10x10()
    print("data shape:", data.shape)
    print("lat centers:", lat_centers)
    print("lon centers:", lon_centers)
    for img_root in ["datasets/terra/img_relief", "datasets/terra/img_satellite"]:
        try:
            paths, missing = get_terra_uk_10x10_image_paths(img_root=img_root)
            print(f"{img_root} image paths:", len(paths))
            print(f"{img_root} missing:", len(missing))
            copied, missing, out_path, llm_copied, llm_missing = process_terra_image_root(img_root)
            print(f"{img_root} copied:", copied, "missing:", missing)
            print(f"{img_root} mosaic saved:", out_path)
            print("llm_text copied:", llm_copied, "missing:", llm_missing)
        except Exception as e:
            print(f"{img_root} failed:", e)
