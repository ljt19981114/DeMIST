import os
import json
import argparse
import numpy as np
from PIL import Image

from networks.llava_encoder import LlavaEncoder
from preprocessing.process_nyc import get_nyc_tile_paths, get_nyc_poi_texts


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--nyc_data_path", type=str, default="datasets/nyc/nyc_taxi_flow_matrix.npy",
                        help="NYC data matrix path; supports [T,N,C] taxi flow and [T,N] single-channel crime/service")
    parser.add_argument("--nyc_min_mean", type=float, default=None,
                        help="Filter NYC areas whose mean is below this threshold after NYC data loading")
    return parser.parse_args()


def main():
    args = parse_args()
    model_path = "/data/liujunting/Documents/Other_Model/DeMIST/llava_cpt/LLaVA-7B-v1"
    vision_path = "/data/liujunting/Documents/Other_Model/DeMIST/llava_cpt/clip-vit-large-patch14"
    out_dir = "datasets/nyc/embeddings"
    img_root = "datasets/nyc/ny_tiles"
    area_path = "datasets/nyc/NYC_area.csv"
    area_ids_path = "datasets/nyc/bike_flow_area_sum.csv"
    poi_csv_path = "datasets/nyc/NYC_poi.csv"
    top_k = 5

    os.makedirs(out_dir, exist_ok=True)

    tile_paths_by_area, img_missing = get_nyc_tile_paths(
        img_root=img_root,
        area_path=area_path,
        area_ids_path=area_ids_path,
        flow_path=args.nyc_data_path,
        min_area_mean=args.nyc_min_mean,
    )
    texts, area_ids, text_missing = get_nyc_poi_texts(
        poi_csv_path=poi_csv_path,
        area_ids_path=area_ids_path,
        top_k=top_k,
        flow_path=args.nyc_data_path,
        min_area_mean=args.nyc_min_mean,
    )

    encoder = LlavaEncoder(model_path, vision_path=vision_path, device="cuda:5", dtype="float16")

    img_embs = []
    txt_embs = []
    mapping = []

    for idx, (paths, text, area_id) in enumerate(zip(tile_paths_by_area, texts, area_ids)):
        mapping.append({"index": idx, "area_id": int(area_id), "images": paths, "text": text})
        # Image: mean pooling over tiles
        if paths:
            tile_embs = []
            for p in paths:
                if not os.path.exists(p):
                    continue
                img = Image.open(p).convert("RGB")
                emb = encoder.encode_image(img)
                tile_embs.append(emb.numpy())
                img.close()
            if tile_embs:
                img_embs.append(np.mean(np.stack(tile_embs, axis=0), axis=0))
            else:
                img_embs.append(None)
        else:
            img_embs.append(None)

        # Text
        if text is None or text == "":
            txt_embs.append(None)
        else:
            emb = encoder.encode_text(text)
            txt_embs.append(emb.numpy())

    img_dim = max([e.shape[0] for e in img_embs if e is not None]) if img_embs else 0
    txt_dim = max([e.shape[0] for e in txt_embs if e is not None]) if txt_embs else 0

    img_embs = np.stack([e if e is not None else np.zeros(img_dim, dtype=np.float32) for e in img_embs], axis=0)
    txt_embs = np.stack([e if e is not None else np.zeros(txt_dim, dtype=np.float32) for e in txt_embs], axis=0)
    emb = np.concatenate([img_embs, txt_embs], axis=1)

    np.save(os.path.join(out_dir, "llava_img.npy"), img_embs)
    np.save(os.path.join(out_dir, "llava_txt.npy"), txt_embs)
    np.save(os.path.join(out_dir, "llava_embed.npy"), emb)

    with open(os.path.join(out_dir, "llava_mapping.json"), "w") as f:
        json.dump(
            {
                "model_path": model_path,
                "vision_path": vision_path,
                "img_root": img_root,
                "area_path": area_path,
                "area_ids_path": area_ids_path,
                "poi_csv_path": poi_csv_path,
                "top_k": top_k,
                "nyc_data_path": args.nyc_data_path,
                "nyc_min_mean": args.nyc_min_mean,
                "img_missing": img_missing,
                "text_missing": text_missing,
                "mapping": mapping,
            },
            f,
            indent=2,
        )


if __name__ == "__main__":
    main()
