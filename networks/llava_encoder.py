import torch
from PIL import Image


class LlavaEncoder:
    def __init__(self, model_path, vision_path, device="cuda", dtype="float16"):
        self.device = torch.device(device) if isinstance(device, str) else device
        self.dtype = getattr(torch, dtype) if isinstance(dtype, str) else dtype

        try:
            from transformers import AutoTokenizer, CLIPVisionModel, CLIPImageProcessor
        except Exception as e:
            raise RuntimeError("transformers is required for CLIP + tokenizer.") from e

        try:
            from llava.model import LlavaLlamaForCausalLM
        except Exception as e:
            raise RuntimeError("llava repo is required for old LLaVA loading.") from e

        self.tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=False, local_files_only=True)
        self.model = LlavaLlamaForCausalLM.from_pretrained(
            model_path,
            low_cpu_mem_usage=True,
            device_map=str(self.device),
            local_files_only=True,
            torch_dtype=self.dtype,
        )

        self.vision = CLIPVisionModel.from_pretrained(
            vision_path, local_files_only=True, torch_dtype=self.dtype
        ).to(self.device)
        self.vision.eval()
        self.image_processor = CLIPImageProcessor.from_pretrained(vision_path, local_files_only=True)
        self.model.eval()

    def _get_projector(self):
        if hasattr(self.model, "model") and hasattr(self.model.model, "mm_projector"):
            return self.model.model.mm_projector
        if hasattr(self.model, "mm_projector"):
            return self.model.mm_projector
        raise RuntimeError("mm_projector not found in LLaVA model.")

    @torch.no_grad()
    def encode_image(self, image: Image.Image):
        # Match train_stage1_mllm.py behavior
        inputs = self.image_processor(images=image, return_tensors="pt")
        vision_dtype = next(self.vision.parameters()).dtype
        pixel_values = inputs["pixel_values"].to(self.device, dtype=vision_dtype)

        vision_out = self.vision(pixel_values=pixel_values)
        if hasattr(vision_out, "pooler_output"):
            tile_feats = vision_out.pooler_output
        else:
            tile_feats = vision_out.last_hidden_state.mean(dim=1)

        llava_projector = self._get_projector()
        tile_feats = tile_feats.to(llava_projector.weight.dtype)
        tile_proj = llava_projector(tile_feats)  # [N, hidden]
        n = tile_proj.shape[0]
        tile_proj = tile_proj.unsqueeze(1)  # [N, 1, hidden]

        dummy_text = " "
        enc = self.tokenizer(dummy_text, return_tensors="pt")
        input_ids = enc.input_ids.to(self.device).expand(n, -1)

        outputs = self.model(
            input_ids=input_ids,
            attention_mask=None,
            inputs_embeds=tile_proj,
            output_hidden_states=True,
            return_dict=True,
        )

        tile_emb = outputs.hidden_states[-1].mean(dim=1)
        return tile_emb.squeeze(0).float().cpu()

    @torch.no_grad()
    def encode_text(self, text: str):
        # Match train_stage1_mllm.py behavior
        enc = self.tokenizer(text, return_tensors="pt")
        input_ids = enc.input_ids.to(self.device)

        out = self.model(
            input_ids=input_ids,
            output_hidden_states=True,
            return_dict=True,
        )
        hidden = out.hidden_states[-1].squeeze(0)
        emb = hidden.mean(dim=0)
        return emb.float().cpu()
