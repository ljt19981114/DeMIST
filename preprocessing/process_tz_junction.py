import numpy as np
import pandas as pd


def load_tz_junction_npz(path="datasets/tz-junction/processed_turning_data.npz"):
    with np.load(path) as data:
        return data["data"], {k: data[k] for k in data.files if k != "data"}


def _load_node_ids(node_ids_path):
    if node_ids_path is None:
        return None
    if node_ids_path.endswith(".txt"):
        with open(node_ids_path, "r") as f:
            return [line.strip() for line in f if line.strip()]
    df = pd.read_csv(node_ids_path)
    if df.shape[1] == 0:
        return None
    return df.iloc[:, 0].astype(str).tolist()


def load_tz_junction_data(
    data_path="datasets/tz-junction/processed_turning_data.npz",
    dist_path="datasets/tz-junction/turn_adjacency_edges.csv",
    node_ids_path="datasets/tz-junction/sequence_id_list.txt",
):
    data, extras = load_tz_junction_npz(data_path)
    num_nodes = data.shape[1]

    node_ids = None
    if "ids" in extras:
        node_ids = [str(x) for x in extras["ids"].tolist()]
    if node_ids is None:
        node_ids = _load_node_ids(node_ids_path)

    distances = pd.read_csv(dist_path)
    if node_ids is None:
        unique_ids = sorted(set(distances["from"]).union(distances["to"]))
        if len(unique_ids) != num_nodes:
            raise ValueError(
                f"Found {len(unique_ids)} unique ids in distance file, "
                f"but data has {num_nodes} nodes. "
                "Provide node_ids_path or add 'ids' to the npz file."
            )
        node_ids = unique_ids

    if len(node_ids) != num_nodes:
        raise ValueError(
            f"node_ids length {len(node_ids)} does not match data nodes {num_nodes}."
        )

    dist = np.ones((num_nodes, num_nodes), dtype=np.float32) * np.inf
    node_id_to_ind = {str(node_id): i for i, node_id in enumerate(node_ids)}

    for row in distances.values:
        src = str(row[0])
        dst = str(row[1])
        if src not in node_id_to_ind or dst not in node_id_to_ind:
            continue
        dist[node_id_to_ind[src], node_id_to_ind[dst]] = float(row[2])

    finite_dist = dist.reshape(-1)
    finite_dist = finite_dist[~np.isinf(finite_dist)]
    sigma = finite_dist.std()
    adj = np.exp(-np.square(dist / sigma))

    return adj, data


def get_tz_junction_texts(
    text_csv_path="datasets/tz-junction/junction_text_description.csv",
    node_ids_path="datasets/tz-junction/sequence_id_list.txt",
    data_path="datasets/tz-junction/processed_turning_data.npz",
    text_column="english_description",
):
    node_ids = _load_node_ids(node_ids_path)
    if node_ids is None:
        data, extras = load_tz_junction_npz(data_path)
        if "ids" in extras:
            node_ids = [str(x) for x in extras["ids"].tolist()]
        else:
            raise ValueError("node ids not found; provide node_ids_path or ids in npz.")

    df = pd.read_csv(text_csv_path)
    if "ID" not in df.columns:
        raise ValueError("Text CSV must contain 'ID' column.")
    if text_column not in df.columns:
        raise ValueError(f"Text CSV missing '{text_column}' column.")

    id_to_text = {str(row["ID"]): str(row[text_column]) for _, row in df.iterrows()}
    texts = []
    missing = []
    for node_id in node_ids:
        text = id_to_text.get(str(node_id))
        if text is None:
            missing.append(node_id)
            texts.append("")
        else:
            texts.append(text)
    return texts, node_ids, missing


if __name__ == "__main__":
    data, extras = load_tz_junction_data()
    print("tz-junction data shape:", data.shape, "dtype:", data.dtype)
    print("extra keys:", list(extras.keys()))
