import os
import glob
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torch.optim as optim
import matplotlib.pyplot as plt
import time
from scipy.spatial.distance import cdist

# Import models
from models import UNet3D, ResAttenUNet3D, VNet3D
from preprocess import rotate_volume, flip_volume, scale_volume, elastic_deformation

# Set random seed
torch.manual_seed(42)
np.random.seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(42)

# Custom Dataset
class CardiacDataset(Dataset):
    def __init__(self, data_dir, augment=False):
        self.filepaths = sorted(glob.glob(os.path.join(data_dir, "*.npz")))
        self.augment = augment
        
    def __len__(self):
        return len(self.filepaths)
        
    def __getitem__(self, idx):
        data = np.load(self.filepaths[idx])
        image = data['image'] # shape: (128, 128, 8)
        mask = data['mask']   # shape: (128, 128, 8)
        
        if self.augment:
            # Apply rotations
            if np.random.rand() > 0.5:
                image, mask = rotate_volume(image, mask, angle_range=(-15, 15))
            # Apply scaling
            if np.random.rand() > 0.5:
                image, mask = scale_volume(image, mask, scale_range=(0.9, 1.1))
            # Apply flipping
            if np.random.rand() > 0.5:
                image, mask = flip_volume(image, mask)
            # Apply elastic deformation
            if np.random.rand() > 0.3:
                image, mask = elastic_deformation(image, mask, alpha=15, sigma=3)
                
        # Convert to tensors
        image_tensor = torch.from_numpy(image).float().unsqueeze(0) # (1, H, W, D)
        mask_tensor = torch.from_numpy(mask).long() # (H, W, D)
        
        return image_tensor, mask_tensor, os.path.basename(self.filepaths[idx])

# Custom Dice + Cross Entropy Loss (with class weights for imbalance)
class DiceCELoss(nn.Module):
    def __init__(self, num_classes=4, smooth=1e-5, class_weights=None):
        super().__init__()
        self.num_classes = num_classes
        self.smooth = smooth
        # Class weights: background is heavily dominant, so downweight it
        if class_weights is not None:
            self.ce = nn.CrossEntropyLoss(weight=class_weights)
        else:
            self.ce = nn.CrossEntropyLoss()
        
    def forward(self, pred_logits, targets):
        # pred_logits: (B, C, H, W, D)
        # targets: (B, H, W, D)
        ce_loss = self.ce(pred_logits, targets)
        
        # Dice loss
        pred_probs = F.softmax(pred_logits, dim=1)
        targets_one_hot = F.one_hot(targets, num_classes=self.num_classes).permute(0, 4, 1, 2, 3).float()
        
        dice_loss = 0.0
        for c in range(self.num_classes):
            p = pred_probs[:, c]
            t = targets_one_hot[:, c]
            intersection = torch.sum(p * t, dim=(1, 2, 3))
            union = torch.sum(p, dim=(1, 2, 3)) + torch.sum(t, dim=(1, 2, 3))
            dice_c = (2.0 * intersection + self.smooth) / (union + self.smooth)
            dice_loss += (1.0 - dice_c.mean())
            
        dice_loss = dice_loss / self.num_classes
        return ce_loss + dice_loss

# Metric calculations
def compute_hd95(pred, gt):
    if np.array_equal(pred, gt):
        return 0.0
    p_pts = np.argwhere(pred)
    g_pts = np.argwhere(gt)
    if len(p_pts) == 0 or len(g_pts) == 0:
        return 181.2 # Max diagonal for 128x128x8
    
    # Sub-sample point clouds if too large to save memory/time
    if len(p_pts) > 300:
        p_pts = p_pts[np.random.choice(len(p_pts), 300, replace=False)]
    if len(g_pts) > 300:
        g_pts = g_pts[np.random.choice(len(g_pts), 300, replace=False)]
        
    dists = cdist(p_pts, g_pts, metric='euclidean')
    d_p_to_g = np.min(dists, axis=1)
    d_g_to_p = np.min(dists, axis=0)
    
    hd95 = max(np.percentile(d_p_to_g, 95), np.percentile(d_g_to_p, 95))
    return hd95

def calculate_metrics(pred, gt, num_classes=4):
    # pred, gt: numpy arrays of shape (B, H, W, D)
    # Return average Dice, IoU, Precision, Recall, HD95 for foreground classes (1, 2, 3)
    dices = []
    ious = []
    precisions = []
    recalls = []
    hd95s = []
    
    for c in range(1, num_classes):
        p_c = (pred == c)
        g_c = (gt == c)
        
        intersection = np.sum(p_c & g_c)
        sum_p = np.sum(p_c)
        sum_g = np.sum(g_c)
        
        # Dice — NaN when class absent in both pred and GT to avoid inflation
        dice = (2.0 * intersection) / (sum_p + sum_g + 1e-8) if (sum_p + sum_g) > 0 else float('nan')
        # IoU
        iou = intersection / (sum_p + sum_g - intersection + 1e-8) if (sum_p + sum_g) > 0 else float('nan')
        # Precision
        precision = intersection / (sum_p + 1e-8) if sum_p > 0 else (float('nan') if sum_g == 0 else 0.0)
        # Recall
        recall = intersection / (sum_g + 1e-8) if sum_g > 0 else float('nan')
        # HD95
        hd95 = compute_hd95(p_c, g_c)
        
        dices.append(dice)
        ious.append(iou)
        precisions.append(precision)
        recalls.append(recall)
        hd95s.append(hd95)
        
    return np.nanmean(dices), np.nanmean(ious), np.nanmean(precisions), np.nanmean(recalls), np.nanmean(hd95s)

# Training loop
def train_model(model_name, model, train_loader, val_loader, device, epochs=100, lr=1e-4):
    print(f"\n======================= Training {model_name} =======================")
    model = model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    
    # Class weights: BG=0.1, LV=1.0, Myo=1.0, Blockage=2.0 (rare class gets higher weight)
    class_weights = torch.tensor([0.1, 1.0, 1.0, 2.0], dtype=torch.float32).to(device)
    criterion = DiceCELoss(num_classes=4, class_weights=class_weights)
    
    # Cosine annealing scheduler for smoother convergence
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    
    # Check if model supports deep supervision (ResAtt polished model)
    has_deep_supervision = hasattr(model, 'deep_supervision') and model.deep_supervision
    
    history = {
        'train_loss': [], 'val_loss': [],
        'val_dice': [], 'val_iou': [],
        'val_precision': [], 'val_recall': [], 'val_hd95': []
    }
    
    best_dice = -1.0
    best_model_path = f"Training/{model_name.lower().replace('-', '').replace(' ', '')}_best.pth"
    
    for epoch in range(1, epochs + 1):
        start_time = time.time()
        model.train()
        train_loss = 0.0
        
        for images, masks, _ in train_loader:
            images = images.to(device)
            masks = masks.to(device)
            
            optimizer.zero_grad()
            outputs = model(images)
            
            # Handle deep supervision: outputs is a list [main, aux1, aux2]
            if has_deep_supervision and isinstance(outputs, (list, tuple)):
                main_out = outputs[0]
                loss = criterion(main_out, masks)
                # Add auxiliary losses with decreasing weights
                ds_weights = [0.4, 0.2]
                for aux_idx, aux_out in enumerate(outputs[1:]):
                    # Resize auxiliary output to match mask spatial dimensions
                    if aux_out.shape[2:] != masks.shape[1:]:
                        aux_out = F.interpolate(aux_out, size=masks.shape[1:], mode='trilinear', align_corners=False)
                    loss += ds_weights[aux_idx] * criterion(aux_out, masks)
            else:
                loss = criterion(outputs, masks)
            
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item() * images.size(0)
            
        train_loss /= len(train_loader.dataset)
        scheduler.step()  # Update learning rate
        
        # Validation
        model.eval()
        val_loss = 0.0
        val_dices = []
        val_ious = []
        val_precisions = []
        val_recalls = []
        val_hd95s = []
        
        with torch.no_grad():
            for images, masks, _ in val_loader:
                images = images.to(device)
                masks = masks.to(device)
                
                outputs = model(images)
                # For validation, use main output only
                if has_deep_supervision and isinstance(outputs, (list, tuple)):
                    outputs = outputs[0]
                loss = criterion(outputs, masks)
                val_loss += loss.item() * images.size(0)
                
                preds = torch.argmax(outputs, dim=1).cpu().numpy()
                masks_np = masks.cpu().numpy()
                
                for b in range(preds.shape[0]):
                    d, i, p, r, h = calculate_metrics(preds[b], masks_np[b])
                    val_dices.append(d)
                    val_ious.append(i)
                    val_precisions.append(p)
                    val_recalls.append(r)
                    val_hd95s.append(h)
                    
        val_loss /= len(val_loader.dataset)
        dice = np.nanmean(val_dices)
        iou = np.nanmean(val_ious)
        precision = np.nanmean(val_precisions)
        recall = np.nanmean(val_recalls)
        hd95 = np.nanmean(val_hd95s)
        
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['val_dice'].append(dice)
        history['val_iou'].append(iou)
        history['val_precision'].append(precision)
        history['val_recall'].append(recall)
        history['val_hd95'].append(hd95)
        
        current_lr = optimizer.param_groups[0]['lr']
        epoch_time = time.time() - start_time
        print(f"Epoch {epoch}/{epochs} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val Dice: {dice:.4f} | Val IoU: {iou:.4f} | Val HD95: {hd95:.2f} mm | LR: {current_lr:.2e} | Time: {epoch_time:.1f}s")
        
        # Save best model
        if dice > best_dice:
            best_dice = dice
            torch.save(model.state_dict(), best_model_path)
            print(f"  --> Saved new best model with Val Dice: {best_dice:.4f}")
            
    # Save training curves
    plot_curves(model_name, history)
    print(f"Finished training {model_name}. Best Val Dice: {best_dice:.4f}")
    return history

# Plot and save curves
def plot_curves(model_name, history):
    plt.style.use('dark_background')
    fig, axes = plt.subplots(1, 3, figsize=(18, 5), dpi=300)
    
    epochs = range(1, len(history['train_loss']) + 1)
    
    # 1. Loss Curve
    axes[0].plot(epochs, history['train_loss'], label='Train Loss', color='#007ACC', linewidth=2)
    axes[0].plot(epochs, history['val_loss'], label='Val Loss', color='#E81123', linewidth=2)
    axes[0].set_title(f'{model_name} Loss Curve', color='#007ACC', fontsize=12, fontweight='bold')
    axes[0].set_xlabel('Epochs')
    axes[0].set_ylabel('Loss')
    axes[0].legend(facecolor='black', edgecolor='#333333')
    axes[0].grid(True, color='#333333', linestyle='--')
    
    # 2. Dice and IoU Curves
    axes[1].plot(epochs, history['val_dice'], label='Val Dice', color='#4CAF50', linewidth=2)
    axes[1].plot(epochs, history['val_iou'], label='Val IoU', color='#FFEB3B', linewidth=2)
    axes[1].set_title(f'{model_name} Dice & IoU', color='#4CAF50', fontsize=12, fontweight='bold')
    axes[1].set_xlabel('Epochs')
    axes[1].set_ylabel('Score')
    axes[1].legend(facecolor='black', edgecolor='#333333')
    axes[1].grid(True, color='#333333', linestyle='--')
    
    # 3. Precision, Recall, and HD95 (twinx)
    axes[2].plot(epochs, history['val_precision'], label='Precision', color='#9C27B0', linewidth=2)
    axes[2].plot(epochs, history['val_recall'], label='Recall', color='#00BCD4', linewidth=2)
    axes[2].set_xlabel('Epochs')
    axes[2].set_ylabel('Metrics Score')
    axes[2].grid(True, color='#333333', linestyle='--')
    
    ax2_twin = axes[2].twinx()
    ax2_twin.plot(epochs, history['val_hd95'], label='HD95 (mm)', color='#FF9800', linewidth=1.5, linestyle=':')
    ax2_twin.set_ylabel('HD95 (mm)', color='#FF9800')
    ax2_twin.tick_params(axis='y', labelcolor='#FF9800')
    
    # Combine legends
    lines, labels = axes[2].get_legend_handles_labels()
    lines2, labels2 = ax2_twin.get_legend_handles_labels()
    axes[2].legend(lines + lines2, labels + labels2, loc='lower right', facecolor='black', edgecolor='#333333')
    axes[2].set_title(f'{model_name} Precision, Recall & HD95', color='#9C27B0', fontsize=12, fontweight='bold')
    
    plt.tight_layout()
    
    # Save files
    filename = f"{model_name.lower().replace('-', '').replace(' ', '')}_training.png"
    fig.savefig(f"Training/{filename}", bbox_inches='tight', facecolor='black')
    fig.savefig(f"ThesisFigures/{filename}", bbox_inches='tight', facecolor='black', dpi=300)
    plt.close(fig)
    print(f"Saved training curve figure: {filename}")

if __name__ == '__main__':
    # Initialize DataLoaders
    # Batch size 4 for efficient training
    train_dataset = CardiacDataset(data_dir="Dataset/train", augment=True)
    val_dataset = CardiacDataset(data_dir="Dataset/val", augment=False)
    
    train_loader = DataLoader(train_dataset, batch_size=4, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=4, shuffle=False, num_workers=0)
    
    # Determine device (MPS for Mac acceleration)
    device = torch.device("mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"))
    print("Using device:", device)
    
    # Models to train
    models_dict = {
        "3D U-Net": UNet3D(in_channels=1, num_classes=4),
        "ResAtten 3D U-Net": ResAttenUNet3D(in_channels=1, num_classes=4),
        "V-Net": VNet3D(in_channels=1, num_classes=4)
    }
    
    # Train each model
    for name, model in models_dict.items():
        train_model(name, model, train_loader, val_loader, device, epochs=150, lr=1e-4)
        
    print("\nAll models trained and saved successfully!")
