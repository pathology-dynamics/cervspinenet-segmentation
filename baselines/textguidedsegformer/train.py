import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision.transforms as transforms
import numpy as np
import pandas as pd
import multiprocessing
from piq import SSIMLoss

from models import TextGuided_SegFormer
from dataset import CervicalSpineDataset
from metrics import dice, iou, hd95_score


class DiceLoss(nn.Module):
    def __init__(self, smooth=1e-6):
        super(DiceLoss, self).__init__()
        self.smooth = smooth
    def forward(self, pred, target):
        pred, target = pred.view(-1), target.view(-1)
        intersection = (pred * target).sum()
        return 1 - (2. * intersection + self.smooth) / (pred.sum() + target.sum() + self.smooth)

class FocalLoss(nn.Module):
    def __init__(self, alpha=0.8, gamma=2):
        super(FocalLoss, self).__init__()
        self.alpha, self.gamma = alpha, gamma
    def forward(self, pred, target):
        eps = 1e-6
        pred = pred.clamp(min=eps, max=1 - eps)
        bce = - (self.alpha * target * torch.log(pred) + (1 - self.alpha) * (1 - target) * torch.log(1 - pred))
        return ((1 - pred) ** self.gamma * bce).mean()

def main():
   
    multiprocessing.set_start_method('spawn', force=True)

   
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # --- 1. Pre-compute Text Embeddings with MedCLIP ---
    print("Loading MedCLIP model for text encoding...")
    import open_clip
    medclip_model, _, _ = open_clip.create_model_and_transforms(
        'hf-hub:luhuitong/CLIP-ViT-L-14-448px-MedICaT-ROCO',
        device=device
    )
    tokenizer = open_clip.get_tokenizer('hf-hub:luhuitong/CLIP-ViT-L-14-448px-MedICaT-ROCO')
    
    PROMPT_TEXTS = ['cervical discs', 'C1-C7 discs', 'cervical spine', 'cervical vertebrae', 'cervical intervertebral discs']
    print(f"Encoding prompts using MedCLIP: {PROMPT_TEXTS}")
    tokenized_prompts = tokenizer(PROMPT_TEXTS).to(device)
    
    with torch.no_grad(), torch.cuda.amp.autocast():
        text_features = medclip_model.encode_text(tokenized_prompts)
        text_features /= text_features.norm(dim=-1, keepdim=True)
        target_text_embedding = text_features.mean(dim=0, keepdim=True).float()
    print(f"Text embeddings computed successfully. Dimension: {target_text_embedding.shape[-1]}")

    # --- Training Setup ---
    print("Initializing Text-Guided SegFormer model...")
    model = TextGuided_SegFormer(
        text_embedding_dim=target_text_embedding.shape[-1]
    ).to(device)

    SAVE_DIR = "text_guided_segformer_results"
    METRICS_PATH = os.path.join(SAVE_DIR, "text_guided_segformer_metrics.csv")
    MODEL_PATH = os.path.join(SAVE_DIR, "text_guided_segformer_model.pth")
    os.makedirs(SAVE_DIR, exist_ok=True)

    optimizer = optim.AdamW(model.parameters(), lr=5e-5, weight_decay=1e-4)
    dice_loss = DiceLoss()
    focal_loss = FocalLoss()
    ssim_loss = SSIMLoss(data_range=1.0)

    def combined_loss(pred, target):
        if pred.dim() == 3: pred = pred.unsqueeze(1)
        if target.dim() == 3: target = target.unsqueeze(1)
        return (
            0.5 * dice_loss(pred, target) +
            0.3 * focal_loss(pred, target) +
            0.2 * ssim_loss(pred, target)
        )

    transform = transforms.Compose([transforms.Resize((512, 512)), transforms.ToTensor()])
    
    # Update dataset paths as needed
    train_ds = CervicalSpineDataset(
        "/mitchell/ACDF/CSXA_Summer/final_dataset/original/train/images", 
        "/mitchell/ACDF/CSXA_Summer/final_dataset/original/train/labels", 
        target_text_embedding, 
        transform
    )
    val_ds = CervicalSpineDataset(
        "/mitchell/ACDF/CSXA_Summer/final_dataset/original/test/images", 
        "/mitchell/ACDF/CSXA_Summer/final_dataset/original/test/labels", 
        target_text_embedding, 
        transform
    )
    
    train_loader = DataLoader(train_ds, batch_size=1, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=1)

    # --- Training Loop ---
    metrics_log = []
    num_epochs = 50
    print("--- Starting Training ---")
    
    for epoch in range(num_epochs):
        model.train()
        total_loss = 0
        for i, (img, mask, text_emb) in enumerate(train_loader):
            img, mask, text_emb = img.to(device), mask.to(device), text_emb.to(device)
            optimizer.zero_grad()
            pred = model(img, text_emb)
            loss = combined_loss(pred, mask)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            print(f"Epoch {epoch+1}/{num_epochs}, Batch {i+1}/{len(train_loader)}, Loss: {loss.item():.4f}", end='\r')

        model.eval()
        d, i, hd = [], [], []
        with torch.no_grad():
            for img, mask, text_emb in val_loader:
                img, mask, text_emb = img.to(device), mask.to(device), text_emb.to(device)
                pred = model(img, text_emb)
                pred_bin = (pred > 0.5).float()
                d.append(dice(pred_bin, mask).item())
                i.append(iou(pred_bin, mask).item())
                hd.append(hd95_score(pred_bin.squeeze(), mask.squeeze()))

        metrics_log.append({
            'Epoch': epoch+1, 
            'Loss': total_loss/len(train_loader),
            'Dice': np.mean(d), 
            'IoU': np.mean(i), 
            'HD95': np.nanmean(hd),
        })
        print(f"\nEpoch {epoch+1} Summary | Val Loss: {metrics_log[-1]['Loss']:.4f} | Val Dice: {metrics_log[-1]['Dice']:.4f} | Val HD95: {metrics_log[-1]['HD95']:.2f}")

    # --- Save Final Results ---
    pd.DataFrame(metrics_log).to_csv(METRICS_PATH, index=False)
    torch.save(model.state_dict(), MODEL_PATH)
    print("\n----------------------------------------------------")
    print(f"Training completed with Text-Guided SegFormer!")
    print(f"Metrics saved to: {METRICS_PATH}")
    print(f"Model saved to: {MODEL_PATH}")
    print("----------------------------------------------------")

if __name__ == "__main__":
    main()
