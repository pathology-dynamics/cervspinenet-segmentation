import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import SegformerForSemanticSegmentation

class TextGuided_SegFormer(nn.Module):
    """
    A wrapper around SegFormer that modulates encoder features with a text embedding.
    """
    def __init__(self, pretrained_model_name="nvidia/segformer-b1-finetuned-ade-512-512", text_embedding_dim=768):
        super(TextGuided_SegFormer, self).__init__()
        
        # Load the pretrained SegFormer model, configured for a single output class.
        self.segformer = SegformerForSemanticSegmentation.from_pretrained(
            pretrained_model_name,
            num_labels=1,
            ignore_mismatched_sizes=True
        )

        # Get the channel dimension of the last encoder stage's output
        last_hidden_size = self.segformer.config.hidden_sizes[-1]
        
        # Linear layer to project the text embedding to match the image feature dimension
        self.text_projection = nn.Linear(text_embedding_dim, last_hidden_size)

    def forward(self, pixel_values, text_embedding):
        # 1. Get hidden states from the SegFormer's encoder
        outputs = self.segformer.segformer(pixel_values, output_hidden_states=True)
        encoder_hidden_states = outputs.hidden_states # Tuple of feature maps

        # 2. Project text embedding to match the last hidden state's channel dimension
        projected_text = self.text_projection(text_embedding) # [B, C]
        
        # 3. Modulate the last (most semantically rich) feature map from the encoder
        last_hidden_state = encoder_hidden_states[-1] # Shape: [B, C, H', W']
        
        # Reshape text features for broadcasting: [B, C] -> [B, C, 1, 1]
        text_modulation = projected_text.unsqueeze(-1).unsqueeze(-1)
        
        # Modulate features by element-wise multiplication
        modulated_last_hidden_state = last_hidden_state * text_modulation
        
        # 4. Create a new tuple of hidden states with the modulated one
        modified_hidden_states = encoder_hidden_states[:-1] + (modulated_last_hidden_state,)

        # 5. Pass the guided features to the decoder head
        logits = self.segformer.decode_head(modified_hidden_states) # Shape: [B, 1, H/4, W/4]

        # 6. Upsample logits to the original image size
        upsampled_logits = F.interpolate(
            logits,
            size=pixel_values.shape[-2:], # (H, W) of the input image
            mode='bilinear',
            align_corners=False
        )
        
        return torch.sigmoid(upsampled_logits)