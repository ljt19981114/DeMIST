import os
import json
import numpy as np

from networks.llava_encoder import LlavaEncoder
from preprocessing.process_tz_junction import get_tz_junction_texts


def main():
    model_path = "/data/liujunting/Documents/Other_Model/smartedit/checkpoints/LLaVA-7B-v1"
    vision_path = "/data/liujunting/Documents/Other_Model/DeMIST/llava_cpt/clip-vit-large-patch14"
    out_dir = "datasets/tz-junction/embeddings"
    text_csv = "datasets/tz-junction/junction_text_description.csv"
    node_ids_path = "datasets/tz-junction/sequence_id_list.txt"

    os.makedirs(out_dir, exist_ok=True)

    texts, node_ids, missing = get_tz_junction_texts(
        text_csv_path=text_csv,
        node_ids_path=node_ids_path,
        text_column="english_description",
    )

    encoder = LlavaEncoder(model_path, vision_path=vision_path, device="cuda", dtype="float16")

    txt_embs = []
    for text in texts:
        if text is None or text == "":
            txt_embs.append(None)
        else:
            emb = encoder.encode_text(text)
            txt_embs.append(emb.numpy())

    txt_dim = max([e.shape[0] for e in txt_embs if e is not None]) if txt_embs else 0
    txt_embs = np.stack([e if e is not None else np.zeros(txt_dim, dtype=np.float32) for e in txt_embs], axis=0)

    np.save(os.path.join(out_dir, "llava_txt.npy"), txt_embs)

    with open(os.path.join(out_dir, "llava_mapping.json"), "w") as f:
        json.dump(
            {
                "model_path": model_path,
                "vision_path": vision_path,
                "text_csv": text_csv,
                "node_ids_path": node_ids_path,
                "text_column": "english_description",
                "missing_ids": missing,
                "node_ids": node_ids,
            },
            f,
            indent=2,
        )


if __name__ == "__main__":
    main()
