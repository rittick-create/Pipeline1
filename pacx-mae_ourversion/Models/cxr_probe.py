"""Reference CXR classifier with a strict loader for the local Stage 2 checkpoint."""

import torch
from peft import LoraConfig, get_peft_model
from .models import CXRModel, MAECXREncoder


class CXRProbe(CXRModel):
    def __init__(self, stage2_checkpoint, num_classes=14):
        super().__init__(num_classes=num_classes, mode="pacx",
                         model_checkpoints=str(stage2_checkpoint),
                         unfreeze_backbone=False)

    def _build_backbone(self):
        saved = torch.load(self.model_checkpoints, map_location="cpu",
                           weights_only=False, mmap=True)
        hp = saved["hyper_parameters"]
        base = MAECXREncoder(embed_dim=768, depth=12, num_heads=12)
        if hp["tuning_strategy"] != "lora":
            raise ValueError("This comparison expects reference LoRA Stage 2 training")
        encoder = get_peft_model(base, LoraConfig(
            r=hp["lora_r"], lora_alpha=hp["lora_alpha"],
            lora_dropout=hp["lora_dropout"],
            target_modules=["qkv", "fc1", "fc2"], bias="none"))
        state = {k.removeprefix("cxr_encoder."): v
                 for k, v in saved["state_dict"].items()
                 if k.startswith("cxr_encoder.")}
        encoder.load_state_dict(state, strict=True)
        return encoder.merge_and_unload()

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()
        return self
