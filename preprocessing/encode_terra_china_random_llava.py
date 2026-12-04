import os
import json
import numpy as np
from PIL import Image

from networks.llava_encoder import LlavaEncoder
from preprocessing.process_terra_china_random import (
    get_terra_china_random_image_paths,
    get_terra_china_random_llm_paths,
)


def main():
    model_path = "/data/liujunting/Documents/Other_Model/DeMIST/llava_cpt/LLaVA-7B-v1"
    vision_path = "/data/liujunting/Documents/Other_Model/DeMIST/llava_cpt/clip-vit-large-patch14"
    out_dir = "datasets/terra/embeddings_china_random_100"
    img_root = "datasets/terra/img_relief"
    text_root = "datasets/terra/llm_text"

    os.makedirs(out_dir, exist_ok=True)

    encoder = LlavaEncoder(model_path, vision_path=vision_path, device="cuda", dtype="float16")

    img_paths, img_missing = get_terra_china_random_image_paths(img_root=img_root)
    text_paths, text_missing = get_terra_china_random_llm_paths(text_root=text_root)

    if len(img_paths) != len(text_paths):
        raise ValueError(f"Image/text counts differ: {len(img_paths)} vs {len(text_paths)}")

    img_embs = []
    txt_embs = []
    mapping = []

    for idx, (img_path, txt_path) in enumerate(zip(img_paths, text_paths)):
        mapping.append({"index": idx, "image": img_path, "text": txt_path})
        # Image
        if os.path.exists(img_path):
            img = Image.open(img_path).convert("RGB")
            img_emb = encoder.encode_image(img)
            img_embs.append(img_emb.numpy())
            img.close()
        else:
            img_embs.append(None)
        # Text
        if os.path.exists(txt_path):
            with open(txt_path, "r", encoding="utf-8") as f:
                text = f.read().strip()
            txt_emb = encoder.encode_text(text)
            txt_embs.append(txt_emb.numpy())
        else:
            txt_embs.append(None)

    # Fill missing with zeros of proper dim
    img_dim = max([e.shape[0] for e in img_embs if e is not None])
    txt_dim = max([e.shape[0] for e in txt_embs if e is not None])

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
                "text_root": text_root,
                "img_missing": img_missing,
                "text_missing": text_missing,
                "mapping": mapping,
            },
            f,
            indent=2,
        )


if __name__ == "__main__":
    main()
