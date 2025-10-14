import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torchvision.transforms as transforms
import numpy as np
import pandas as pd
import open_clip

from models import TextGuided_SegFormer
from dataset import CervicalSpineDataset
from metrics import calculate_all_metrics

def main():
    # --- Device Setup ---
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # --- Pre-compute Text Embeddings with MedCLIP ---
    print("Loading MedCLIP model for text encoding...")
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

    # --- Setup Paths ---
    SAVE_DIR = "text_guided_segformer_results"
    MODEL_PATH = os.path.join(SAVE_DIR, "text_guided_segformer_model.pth")
    REPORT_PATH = os.path.join(SAVE_DIR, "evaluation_report.txt")
    CSV_PATH = os.path.join(SAVE_DIR, "evaluation_full_results.csv")

    os.makedirs(SAVE_DIR, exist_ok=True)

    # --- Load Model ---
    print(f"Loading trained model from: {MODEL_PATH}")
    model = TextGuided_SegFormer(text_embedding_dim=target_text_embedding.shape[-1]).to(device)
    
    try:
        model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    except FileNotFoundError:
        print(f"ERROR: Model file not found at {MODEL_PATH}. Please train the model first.")
        exit()
    
    model.eval()

    # --- Load Test Dataset ---
    val_dataset = CervicalSpineDataset(
        "/mitchell/ACDF/CSXA_Summer/final_dataset/original/test/images",
        "/mitchell/ACDF/CSXA_Summer/final_dataset/original/test/labels",
        target_text_embedding,
        transform=transforms.Compose([transforms.Resize((512, 512)), transforms.ToTensor()])
    )
    val_loader = DataLoader(val_dataset, batch_size=1)

    # --- Run Evaluation ---
    results = []
    print("\nStarting evaluation...")
    with torch.no_grad():
        for i, (img, mask, text_emb, filename) in enumerate(val_loader):
            print(f"  > Evaluating image {i+1}/{len(val_loader)}: {filename[0]}", end='\r')
            img, mask, text_emb = img.to(device), mask.to(device), text_emb.to(device)
            filename_str = filename[0]

            # Perform inference with text_emb
            pred = model(img, text_emb)
            pred_bin = (pred > 0.5).float()

            # Calculate all metrics for this image
            metrics = calculate_all_metrics(pred_bin, mask)
            metrics['Filename'] = filename_str
            results.append(metrics)
            
    print("\nEvaluation complete.                                 ")

    # --- Process and Save Results ---
    df = pd.DataFrame(results)
    df.to_csv(CSV_PATH, index=False)

    with open(REPORT_PATH, "w") as f:
        f.write("="*25 + " EVALUATION REPORT " + "="*25 + "\n\n")

        # --- Overall Mean Metrics ---
        f.write("=== MEAN METRICS (ACROSS ALL TEST IMAGES) ===\n")
        mean_metrics = df.drop(columns=['Filename']).apply(np.nanmean, axis=0)
        f.write(mean_metrics.to_string(float_format="%.4f"))
        f.write("\n\n")

        # --- Best Performance Metrics ---
        f.write("=== BEST PERFORMANCE METRICS ===\n")
        metrics_to_maximize = ['Dice', 'IoU', 'Precision', 'Recall', 'F1_Score', 'SSIM', 'VS']
        metrics_to_minimize = ['HD95']

        for col in metrics_to_maximize:
            best_row = df.loc[df[col].idxmax()]
            f.write(f"Highest {col}: {best_row[col]:.4f} (Image: {best_row['Filename']})\n")

        for col in metrics_to_minimize:
            if not df[col].isnull().all():
                best_row = df.loc[df[col].idxmin(skipna=True)]
                f.write(f"Lowest {col}:  {best_row[col]:.4f} (Image: {best_row['Filename']})\n")
            else:
                f.write(f"Lowest {col}: All values are NaN (No valid targets found)\n")

    print(f"\nEvaluation report successfully saved to: {REPORT_PATH}")
    print(f" Full CSV results saved to: {CSV_PATH}")

if __name__ == "__main__":
    main()