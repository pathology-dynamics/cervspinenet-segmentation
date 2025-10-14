import os
import torch
import numpy as np
import cv2
import matplotlib.pyplot as plt
from PIL import Image
import torchvision.transforms as transforms
import open_clip

from models import TextGuided_SegFormer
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

    # --- Define Paths ---
    # Update these paths for your inference
    image_path = "/mitchell/ACDF/CSXA_Summer/final_dataset/original/test/images/0001035.png"
    mask_path = "/mitchell/ACDF/CSXA_Summer/final_dataset/original/test/labels/0001035_mask.png"  # Optional, for comparison
    
    SAVE_DIR = "text_guided_segformer_results"
    MODEL_PATH = os.path.join(SAVE_DIR, "text_guided_segformer_model.pth")
    os.makedirs(SAVE_DIR, exist_ok=True)

    # --- Load Model ---
    print("Loading trained model...")
    model = TextGuided_SegFormer(text_embedding_dim=target_text_embedding.shape[-1]).to(device)
    
    try:
        model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    except FileNotFoundError:
        print(f"ERROR: Model file not found at {MODEL_PATH}. Please train the model first.")
        return
    
    model.eval()
    print("Model loaded successfully.")

    # --- Load and Preprocess Image ---
    transform = transforms.Compose([
        transforms.Resize((512, 512)),
        transforms.ToTensor()
    ])

    # Load Input Image
    image = cv2.imread(image_path)
    if image is None:
        print(f"ERROR: Could not read image from {image_path}")
        return
        
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image_pil = Image.fromarray(image_rgb)
    image_tensor = transform(image_pil).unsqueeze(0).to(device)

    # Load Ground Truth Mask (if available)
    gt_mask = None
    if os.path.exists(mask_path):
        gt_mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        gt_mask_pil = Image.fromarray(gt_mask)
        gt_tensor = transform(gt_mask_pil).unsqueeze(0).to(device)

    # --- Run Inference ---
    print("Running inference...")
    with torch.no_grad():
        pred_tensor = model(image_tensor, target_text_embedding)
        pred_bin_tensor = (pred_tensor > 0.5).float()

    # --- Calculate Metrics if GT available ---
    if gt_mask is not None:
        metrics = calculate_all_metrics(pred_bin_tensor, gt_tensor)
        print("\n=== INFERENCE METRICS ===")
        for metric_name, value in metrics.items():
            print(f"{metric_name}: {value:.4f}")

    # --- Post-process for Visualization ---
    pred_np = (pred_bin_tensor.squeeze().cpu().numpy() * 255).astype(np.uint8)
    image_resized = cv2.resize(image_rgb, (512, 512))

    # Create visualization
    if gt_mask is not None:
        gt_np = (gt_tensor.squeeze().cpu().numpy() * 255).astype(np.uint8)
        
        # Create error overlay
        error_overlay = np.zeros_like(image_resized)
        pred_mask_bool = pred_np > 127
        gt_mask_bool = gt_np > 127

        error_overlay[(gt_mask_bool == True) & (pred_mask_bool == True)] = [0, 255, 0]   # Green
        error_overlay[(gt_mask_bool == False) & (pred_mask_bool == True)] = [255, 0, 0]  # Red
        error_overlay[(gt_mask_bool == True) & (pred_mask_bool == False)] = [0, 0, 255]  # Blue

        blended_image = cv2.addWeighted(image_resized, 0.6, error_overlay, 0.4, 0)

        # Plot with ground truth
        fig, axs = plt.subplots(1, 4, figsize=(24, 6))
        axs[0].imshow(image_resized)
        axs[0].set_title("Original Image")
        axs[0].axis("off")

        axs[1].imshow(gt_np, cmap='gray')
        axs[1].set_title("Ground Truth Mask")
        axs[1].axis("off")

        axs[2].imshow(pred_np, cmap='gray')
        axs[2].set_title("Predicted Mask")
        axs[2].axis("off")

        axs[3].imshow(blended_image)
        axs[3].set_title("Error Visualization (TP:G, FP:R, FN:B)")
        axs[3].axis("off")
    else:
        # Plot without ground truth
        fig, axs = plt.subplots(1, 2, figsize=(12, 6))
        axs[0].imshow(image_resized)
        axs[0].set_title("Original Image")
        axs[0].axis("off")

        axs[1].imshow(pred_np, cmap='gray')
        axs[1].set_title("Predicted Mask")
        axs[1].axis("off")

    plt.tight_layout()
    output_path = os.path.join(SAVE_DIR, "inference_visualization.png")
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.show()

    print(f"\nVisualization saved as '{output_path}'")

if __name__ == "__main__":
    main()