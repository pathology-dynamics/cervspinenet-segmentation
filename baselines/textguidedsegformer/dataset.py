import os
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision import transforms as T
from PIL import Image

class CervicalSpineDataset(Dataset):
    """
    Custom dataset for cervical spine segmentation that includes text embeddings.
    
    Returns:
        - image: FloatTensor [3, H, W] in [0, 1]
        - mask: FloatTensor [1, H, W] in {0, 1}
        - text_embedding: FloatTensor [text_embedding_dim]
        - filename: str
    """
    def __init__(self, image_dir, mask_dir, text_embedding=None, resize=(512, 512), transform=None):
        """
        Args:
            image_dir (str): Directory with input images
            mask_dir (str): Directory with ground truth masks
            text_embedding (torch.Tensor): Pre-computed text embedding for text-guided segmentation
            resize (tuple): Target size for resizing images and masks
            transform (callable, optional): Optional transform to be applied on both image and mask
        """
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.text_embedding = text_embedding
        self.resize = resize
        
        # Get sorted lists of filenames
        self.image_filenames = sorted([f for f in os.listdir(image_dir) if f.endswith(('.png', '.jpg', '.jpeg'))])
        self.mask_filenames = sorted([f for f in os.listdir(mask_dir) if f.endswith(('.png', '.jpg', '.jpeg'))])
        
        # Validate that we have matching images and masks
        assert len(self.image_filenames) == len(self.mask_filenames), \
            f"Images and masks count mismatch. Images: {len(self.image_filenames)}, Masks: {len(self.mask_filenames)}"
        
        # Validate filename correspondence (assuming same base names)
        for img_name, mask_name in zip(self.image_filenames, self.mask_filenames):
            img_base = os.path.splitext(img_name)[0]
            mask_base = os.path.splitext(mask_name)[0]
            # Allow for common naming patterns like image.png and image_mask.png
            if not (img_base == mask_base or img_base in mask_base or mask_base in img_base):
                print(f"Warning: Potential mismatch - Image: {img_name}, Mask: {mask_name}")

        # Set up transforms
        if transform is not None:
            self.transform_img = transform
            self.transform_mask = transform
        else:
            self.transform_img = T.Compose([
                T.ToPILImage(),
                T.Resize(resize),
                T.ToTensor(),              
            ])
            self.transform_mask = T.Compose([
                T.ToPILImage(),
                T.Resize(resize, interpolation=T.InterpolationMode.NEAREST),
                T.ToTensor(),               
            ])

    def __len__(self):
        """Return the number of samples in the dataset."""
        return len(self.image_filenames)

    def __getitem__(self, idx):
        """
        Get a sample from the dataset.
        
        Args:
            idx (int): Index of the sample
            
        Returns:
            tuple: (image, mask, text_embedding, filename)
        """
        img_name = self.image_filenames[idx]
        mask_name = self.mask_filenames[idx]

        img_path = os.path.join(self.image_dir, img_name)
        mask_path = os.path.join(self.mask_dir, mask_name)

        # Load and preprocess image
        image = cv2.imread(img_path, cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(f"Could not read image: {img_path}")
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

        # Load and preprocess mask
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise FileNotFoundError(f"Could not read mask: {mask_path}")
        mask_binary = (mask > 127).astype(np.float32)

        # Apply transforms
        image_tensor = self.transform_img((image_rgb * 255).astype(np.uint8))      
        mask_tensor = self.transform_mask((mask_binary * 255).astype(np.uint8))     
        mask_tensor = (mask_tensor > 0.5).float()

        # Return text embedding if provided
        if self.text_embedding is not None:
            return image_tensor, mask_tensor, self.text_embedding.squeeze(0), img_name
        else:
            # Return zeros as text embedding if not provided (for compatibility)
            dummy_embedding = torch.zeros(768)  # Default MedCLIP dimension
            return image_tensor, mask_tensor, dummy_embedding, img_name

    def get_filename(self, idx):
        """Get the filename for a given index without loading the data."""
        return self.image_filenames[idx]

    def get_all_filenames(self):
        """Get all image filenames in the dataset."""
        return self.image_filenames


class CervicalSpineInferenceDataset(Dataset):
    """
    Dataset for inference only (no masks required).
    
    Returns:
        - image: FloatTensor [3, H, W] in [0, 1]
        - text_embedding: FloatTensor [text_embedding_dim]
        - filename: str
    """
    def __init__(self, image_dir, text_embedding=None, resize=(512, 512), transform=None):
        """
        Args:
            image_dir (str): Directory with input images
            text_embedding (torch.Tensor): Pre-computed text embedding for text-guided segmentation
            resize (tuple): Target size for resizing images
            transform (callable, optional): Optional transform to be applied on images
        """
        self.image_dir = image_dir
        self.text_embedding = text_embedding
        self.resize = resize
        
        # Get sorted lists of image filenames
        self.image_filenames = sorted([f for f in os.listdir(image_dir) if f.endswith(('.png', '.jpg', '.jpeg'))])
        
        # Set up transforms
        if transform is not None:
            self.transform_img = transform
        else:
            self.transform_img = T.Compose([
                T.ToPILImage(),
                T.Resize(resize),
                T.ToTensor(),              
            ])

    def __len__(self):
        """Return the number of samples in the dataset."""
        return len(self.image_filenames)

    def __getitem__(self, idx):
        """
        Get a sample from the dataset.
        
        Args:
            idx (int): Index of the sample
            
        Returns:
            tuple: (image, text_embedding, filename)
        """
        img_name = self.image_filenames[idx]
        img_path = os.path.join(self.image_dir, img_name)

        # Load and preprocess image
        image = cv2.imread(img_path, cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(f"Could not read image: {img_path}")
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

        # Apply transforms
        image_tensor = self.transform_img((image_rgb * 255).astype(np.uint8))

        # Return text embedding if provided
        if self.text_embedding is not None:
            return image_tensor, self.text_embedding.squeeze(0), img_name
        else:
            # Return zeros as text embedding if not provided (for compatibility)
            dummy_embedding = torch.zeros(768)  # Default MedCLIP dimension
            return image_tensor, dummy_embedding, img_name


def create_data_loaders(train_image_dir, train_mask_dir, val_image_dir, val_mask_dir, 
                       text_embedding, batch_size=4, resize=(512, 512), num_workers=4):
    """
    Helper function to create training and validation data loaders.
    
    Args:
        train_image_dir (str): Training images directory
        train_mask_dir (str): Training masks directory
        val_image_dir (str): Validation images directory
        val_mask_dir (str): Validation masks directory
        text_embedding (torch.Tensor): Pre-computed text embedding
        batch_size (int): Batch size for data loaders
        resize (tuple): Target size for resizing
        num_workers (int): Number of workers for data loading
        
    Returns:
        tuple: (train_loader, val_loader)
    """
    transform = T.Compose([
        T.ToPILImage(),
        T.Resize(resize),
        T.ToTensor(),
    ])
    
    train_dataset = CervicalSpineDataset(
        train_image_dir, train_mask_dir, text_embedding, resize, transform
    )
    
    val_dataset = CervicalSpineDataset(
        val_image_dir, val_mask_dir, text_embedding, resize, transform
    )
    
    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers
    )
    
    val_loader = torch.utils.data.DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )
    
    return train_loader, val_loader


if __name__ == "__main__":

    # Simple test to verify dataset functionality
    dataset = CervicalSpineDataset(
        image_dir="path/to/images",
        mask_dir="path/to/masks",
        text_embedding=torch.randn(1, 768),  # Example embedding
        resize=(512, 512)
    )
    print(f"Dataset size: {len(dataset)}")
    img, mask, text_emb, filename = dataset[0]
    print(f"Image shape: {img.shape}, Mask shape: {mask.shape}, Text Embedding shape: {text_emb.shape}, Filename: {filename}")