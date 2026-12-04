import os
import numpy as np
import pandas as pd
from shapely import wkt
from shapely.geometry import Point

def load_nyc_bike_data(
    flow_path="datasets/nyc/nyc_taxi_flow_matrix.npy",
    area_path="datasets/nyc/NYC_area.csv",
    area_ids_path="datasets/nyc/bike_flow_area_sum.csv",
    distance_threshold_km=5.0,
    min_area_mean=None,
):
    """
    Build adjacency by distance threshold and return (A, X) for NYC bike flow.

    Returns
    -------
    adj : np.ndarray, shape [N, N]
    X   : np.ndarray, shape [N, T]
    """
    X, area_ids = _load_nyc_flow_with_area_ids(
        flow_path=flow_path,
        area_ids_path=area_ids_path,
        min_area_mean=min_area_mean,
    )
    num_nodes = X.shape[0]

    area_df = pd.read_csv(area_path)
    if "OBJECTID" not in area_df.columns or "geometry" not in area_df.columns:
        raise ValueError("NYC_area.csv must contain OBJECTID and geometry columns.")

    if len(area_ids) != num_nodes:
        raise ValueError(
            f"area_id count {len(area_ids)} does not match flow nodes {num_nodes}."
        )

    area_df = area_df.copy()
    area_df["OBJECTID"] = area_df["OBJECTID"].astype(int)
    area_df = area_df.set_index("OBJECTID")

    missing = [aid for aid in area_ids if aid not in area_df.index]
    if missing:
        raise ValueError(f"Missing {len(missing)} area ids in NYC_area.csv, e.g. {missing[:5]}")

    # Keep NYC areas in the same order as flow columns
    area_df = area_df.loc[area_ids]

    geoms = area_df["geometry"].apply(wkt.loads)

    # boundary adjacency with Gaussian distance weights (default & only)
    n = len(geoms)
    adj_mask = np.zeros((n, n), dtype=np.float32)
    geom_list = list(geoms.values)
    eps = 1e-6
    buffered = [g.buffer(eps) for g in geom_list]
    for i in range(n):
        gi = buffered[i]
        for j in range(i + 1, n):
            gj = buffered[j]
            if gi.intersects(gj):
                adj_mask[i, j] = 1.0
                adj_mask[j, i] = 1.0
    adj = adj_mask.astype(np.float32)

    return adj, X


def _load_nyc_flow_with_area_ids(
    flow_path="datasets/nyc/nyc_taxi_flow_matrix.npy",
    area_ids_path="datasets/nyc/bike_flow_area_sum.csv",
    min_area_mean=None,
):
    flow = np.load(flow_path)

    flow_area_df = pd.read_csv(area_ids_path)
    if "area_id" not in flow_area_df.columns:
        raise ValueError("bike_flow_area_sum.csv must contain area_id column.")

    area_ids = [int(x) for x in flow_area_df["area_id"].tolist()]
    if flow.ndim == 3:
        if flow.shape[2] < 1:
            raise ValueError(f"Unexpected flow shape {flow.shape}, expected [T, N, C>=1] for multi-channel NYC data.")
        X = flow[:, :, 0].T  # [N, T]
    elif flow.ndim == 2:
        X = flow.T  # [N, T]
    else:
        raise ValueError(f"Unexpected flow shape {flow.shape}, expected [T, N] or [T, N, C].")

    if len(area_ids) != X.shape[0]:
        raise ValueError(
            f"area_id count {len(area_ids)} does not match flow nodes {X.shape[0]}."
        )

    if min_area_mean is None:
        return X, area_ids

    node_mean = X.mean(axis=1)
    keep_mask = node_mean >= float(min_area_mean)
    kept = int(keep_mask.sum())
    total = int(len(keep_mask))
    if kept == 0:
        raise ValueError(f"No NYC areas remain after applying min_area_mean={min_area_mean}.")
    if kept == total:
        return X, area_ids

    print(f"NYC mean filter: keeping {kept}/{total} areas with mean >= {float(min_area_mean):.4f}")
    X = X[keep_mask]
    area_ids = [aid for aid, keep in zip(area_ids, keep_mask) if keep]
    return X, area_ids


def _load_nyc_area_geoms(area_path):
    area_df = pd.read_csv(area_path)
    if "OBJECTID" not in area_df.columns or "geometry" not in area_df.columns:
        raise ValueError("NYC_area.csv must contain OBJECTID and geometry columns.")
    area_df = area_df.copy()
    area_df["OBJECTID"] = area_df["OBJECTID"].astype(int)
    area_df = area_df.set_index("OBJECTID")
    geoms = area_df["geometry"].apply(wkt.loads)
    return area_df, geoms


def _load_nyc_area_ids(
    area_ids_path,
    flow_path="datasets/nyc/nyc_taxi_flow_matrix.npy",
    min_area_mean=None,
):
    _, area_ids = _load_nyc_flow_with_area_ids(
        flow_path=flow_path,
        area_ids_path=area_ids_path,
        min_area_mean=min_area_mean,
    )
    return area_ids


def get_nyc_tile_paths(
    img_root="datasets/nyc/ny_tiles",
    area_path="datasets/nyc/NYC_area.csv",
    area_ids_path="datasets/nyc/bike_flow_area_sum.csv",
    flow_path="datasets/nyc/nyc_taxi_flow_matrix.npy",
    min_area_mean=None,
):
    area_ids = _load_nyc_area_ids(
        area_ids_path,
        flow_path=flow_path,
        min_area_mean=min_area_mean,
    )
    area_df, geoms = _load_nyc_area_geoms(area_path)

    missing = [aid for aid in area_ids if aid not in area_df.index]
    if missing:
        raise ValueError(f"Missing {len(missing)} area ids in NYC_area.csv, e.g. {missing[:5]}")

    # Keep NYC areas in the same order as flow columns
    area_df = area_df.loc[area_ids]
    geoms = geoms.loc[area_ids]

    tile_paths = [f for f in os.listdir(img_root) if f.endswith(".jpg")]
    tile_records = []
    for fname in tile_paths:
        p = os.path.join(img_root, fname)
        try:
            base = os.path.splitext(fname)[0]
            parts = base.split("_")
            if len(parts) >= 3:
                lat = float(parts[-2])
                lon = float(parts[-1])
                point = Point(lon, lat)
                area_id = None
                for aid, geom in geoms.items():
                    if geom.contains(point):
                        area_id = int(aid)
                        break
                if area_id is not None:
                    tile_records.append((p, area_id, lat, lon))
        except Exception:
            continue

    tile_df = pd.DataFrame(tile_records, columns=["path", "area_id", "lat", "lon"])
    matched_areas = set(tile_df["area_id"].tolist())
    missing_areas = [aid for aid in area_ids if aid not in matched_areas]

    if len(missing_areas) > 0:
        all_tile_coords = []
        for fname in tile_paths:
            try:
                base = os.path.splitext(fname)[0]
                parts = base.split("_")
                if len(parts) >= 3:
                    lat = float(parts[-2])
                    lon = float(parts[-1])
                    all_tile_coords.append((os.path.join(img_root, fname), lat, lon))
            except Exception:
                continue
        supplement = []
        for aid in missing_areas:
            geom = geoms.loc[aid]
            centroid = geom.centroid
            c_lat, c_lon = centroid.y, centroid.x
            min_dist = float("inf")
            nearest = None
            for p, tlat, tlon in all_tile_coords:
                d = (c_lat - tlat) ** 2 + (c_lon - tlon) ** 2
                if d < min_dist:
                    min_dist = d
                    nearest = (p, aid, tlat, tlon)
            if nearest:
                supplement.append(nearest)
        if len(supplement) > 0:
            sup_df = pd.DataFrame(supplement, columns=["path", "area_id", "lat", "lon"])
            tile_df = pd.concat([tile_df, sup_df], ignore_index=True)

    tile_paths_by_area = {aid: [] for aid in area_ids}
    for _, row in tile_df.iterrows():
        tile_paths_by_area[int(row["area_id"])].append(row["path"])

    ordered_paths = [tile_paths_by_area[aid] for aid in area_ids]
    missing = [area_ids[i] for i, paths in enumerate(ordered_paths) if len(paths) == 0]
    return ordered_paths, missing


def get_nyc_poi_texts(
    poi_csv_path="datasets/nyc/NYC_poi.csv",
    area_ids_path="datasets/nyc/bike_flow_area_sum.csv",
    top_k=5,
    flow_path="datasets/nyc/nyc_taxi_flow_matrix.npy",
    min_area_mean=None,
):
    area_ids = _load_nyc_area_ids(
        area_ids_path,
        flow_path=flow_path,
        min_area_mean=min_area_mean,
    )
    poi_df = pd.read_csv(poi_csv_path)
    if "area_id" not in poi_df.columns or "cate" not in poi_df.columns:
        raise ValueError("NYC_poi.csv must contain area_id and cate columns.")

    poi_df = poi_df.dropna(subset=["area_id", "cate"])
    poi_df["area_id"] = poi_df["area_id"].astype(int)

    counts = poi_df.groupby(["area_id", "cate"]).size().reset_index(name="count")
    area_to_counts = {}
    for aid, group in counts.groupby("area_id"):
        area_to_counts[int(aid)] = group.sort_values("count", ascending=False)

    texts = []
    missing = []
    for aid in area_ids:
        group = area_to_counts.get(int(aid))
        if group is None or group.empty:
            missing.append(aid)
            texts.append("This area has no recorded POI.")
            continue
        top = group.head(top_k)
        top_categories = top["cate"].tolist()
        main_category = top_categories[0]
        total = int(group["count"].sum())
        top_list = ", ".join(top_categories)
        text = (
            f"This area is dominated by {main_category} POIs. "
            f"Top categories include: {top_list}. "
            f"Total POI count: {total}."
        )
        texts.append(text)
    return texts, area_ids, missing


def export_nyc_poi_texts(
    out_dir="datasets/nyc/llm_text",
    poi_csv_path="datasets/nyc/NYC_poi.csv",
    area_ids_path="datasets/nyc/bike_flow_area_sum.csv",
    top_k=5,
    flow_path="datasets/nyc/nyc_taxi_flow_matrix.npy",
    min_area_mean=None,
):
    os.makedirs(out_dir, exist_ok=True)
    texts, area_ids, missing = get_nyc_poi_texts(
        poi_csv_path=poi_csv_path,
        area_ids_path=area_ids_path,
        top_k=top_k,
        flow_path=flow_path,
        min_area_mean=min_area_mean,
    )
    for aid, text in zip(area_ids, texts):
        out_path = os.path.join(out_dir, f"nyc_area_{aid}.txt")
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(text)
    return len(texts), missing


if __name__ == "__main__":
    A, X = load_nyc_bike_data()
    print("adj shape:", A.shape)
    print("X shape:", X.shape)
