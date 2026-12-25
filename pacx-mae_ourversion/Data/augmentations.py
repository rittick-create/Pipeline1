import torch
from torch import nn
from torchvision import transforms as T

class UnNormalize(nn.Module):
    def __init__(self, mean, std):
        super().__init__()
        self.mean = torch.tensor(mean).view(3, 1, 1)
        self.std = torch.tensor(std).view(3, 1, 1)

    def forward(self, tensor):
        # x = (x - mean) / std  <-- Original Normalization
        # x * std + mean        <-- Undo
        return tensor * self.std.to(tensor.device) + self.mean.to(tensor.device)

class RobustTrainTransforms(nn.Module):
    def __init__(self, img_size):
        super().__init__()
        self.mean = [0.485, 0.456, 0.406]
        self.std = [0.229, 0.224, 0.225]
        
        # 1. The Fixers
        self.un_norm = UnNormalize(self.mean, self.std)
        self.re_norm = T.Normalize(self.mean, self.std)
        
        # 2. The Augmentations (Operate in [0, 1] space)
        self.aug_pipeline = T.Compose([
            # Strong Geometric Augmentation
            T.RandomResizedCrop(
                size=img_size,
                scale=(0.75, 1.0),      # Safe for 10k regime
                ratio=(0.85, 1.15),
                antialias=True,
            ),
            
            T.RandomApply([
                T.RandomAffine(
                    degrees=10, 
                    translate=(0.1, 0.1),
                    scale=(0.9, 1.1),
                    fill=0,
                )
            ], p=0.6),

            # Intensity Augmentation (Now mathematically valid)
            T.RandomApply([
                T.ColorJitter(
                    brightness=0.2, 
                    contrast=0.2, 
                    saturation=0, 
                    hue=0
                )
            ], p=0.3),

            # Blur
            T.RandomApply([T.GaussianBlur(kernel_size=5, sigma=(0.1, 2.0))], p=0.15),
        ])
        
        # 3. Erasing (Best done after re-normalization)
        self.eraser = T.RandomErasing(
            p=0.25,
            scale=(0.02, 0.1),
            ratio=(0.3, 3.3),
            value=0, # 0 is roughly mean in normalized space
        )

    def forward(self, x):
        # x is Normalized Tensor (CheXpert Preprocessing)
        
        # 1. Un-Normalize -> [0, 1]
        x = self.un_norm(x)
        
        # 2. Apply Augmentations
        x = self.aug_pipeline(x)
        
        # 3. Re-Normalize -> Gaussian Distribution
        x = self.re_norm(x)
        
        # 4. Random Erasing
        x = self.eraser(x)
        
        return x
