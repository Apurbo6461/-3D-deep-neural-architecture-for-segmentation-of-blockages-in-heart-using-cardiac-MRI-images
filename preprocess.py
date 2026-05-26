import os
import nibabel as nib
import numpy as np
import scipy.ndimage as ndimage
from scipy.ndimage import gaussian_filter, map_coordinates
import matplotlib.pyplot as plt
import random

# Set random seed for reproducibility
np.random.seed(42)
random.seed(42)

# Create folders
folders = [
    'Dataset/train',
    'Dataset/val',
    'Dataset/test',
    'Preprocessing',
    'Training',
    'Segmentation',
    'BlockageAnalysis',
    'FunctionalValidation',
    'Comparisons',
    'ThesisFigures'
]

for folder in folders:
    os.makedirs(folder, exist_ok=True)
    print(f"Created/verified folder: {folder}")

# 1. Resampling function
def resample_volume(volume, zooms, target_spacing=(1.5, 1.5, 10.0), order=3):
    scale_factors = [zooms[i] / target_spacing[i] for i in range(3)]
    resampled = ndimage.zoom(volume, scale_factors, order=order)
    return resampled

# 2. Normalization function
def normalize_volume(volume):
    mean = volume.mean()
    std = volume.std()
    if std == 0:
        return volume - mean
    return (volume - mean) / (std + 1e-8)

# 3. Resizing function
def resize_volume(volume, target_shape=(128, 128, 8), order=3):
    current_shape = volume.shape
    scale_factors = [target_shape[i] / current_shape[i] for i in range(3)]
    resized = ndimage.zoom(volume, scale_factors, order=order)
    return resized

# 4. Augmentation functions
def rotate_volume(image, mask, angle_range=(-15, 15)):
    angle = np.random.uniform(angle_range[0], angle_range[1])
    # Rotate in the in-plane axes (0, 1)
    rot_image = ndimage.rotate(image, angle, axes=(0, 1), reshape=False, order=3, mode='constant', cval=0.0)
    rot_mask = ndimage.rotate(mask, angle, axes=(0, 1), reshape=False, order=0, mode='constant', cval=0)
    return rot_image, rot_mask

def flip_volume(image, mask):
    # Flip left-right
    if np.random.rand() > 0.5:
        image = np.flip(image, axis=0)
        mask = np.flip(mask, axis=0)
    # Flip up-down
    if np.random.rand() > 0.5:
        image = np.flip(image, axis=1)
        mask = np.flip(mask, axis=1)
    return np.ascontiguousarray(image), np.ascontiguousarray(mask)

def scale_volume(image, mask, scale_range=(0.9, 1.1)):
    scale = np.random.uniform(scale_range[0], scale_range[1])
    h, w, d = image.shape
    
    # Calculate scale factor for in-plane axes
    scaled_image = ndimage.zoom(image, (scale, scale, 1.0), order=3)
    scaled_mask = ndimage.zoom(mask, (scale, scale, 1.0), order=0)
    
    # Crop/pad back to original shape
    def crop_or_pad(arr, target_shape, fill_val=0):
        out = np.full(target_shape, fill_val, dtype=arr.dtype)
        
        # Calculate slices for source and target
        src_slices = []
        tgt_slices = []
        for i in range(3):
            s_len = arr.shape[i]
            t_len = target_shape[i]
            if s_len >= t_len:
                start = (s_len - t_len) // 2
                src_slices.append(slice(start, start + t_len))
                tgt_slices.append(slice(None))
            else:
                start = (t_len - s_len) // 2
                src_slices.append(slice(None))
                tgt_slices.append(slice(start, start + s_len))
                
        out[tuple(tgt_slices)] = arr[tuple(src_slices)]
        return out
        
    return crop_or_pad(scaled_image, (h, w, d), 0.0), crop_or_pad(scaled_mask, (h, w, d), 0)

def elastic_deformation(image, mask, alpha=15, sigma=3):
    shape = image.shape
    random_state = np.random.RandomState(None)
    
    # Generate coarse grid displacement fields (e.g. 16x16x4) to speed up significantly
    coarse_shape = (16, 16, 4)
    dx_coarse = gaussian_filter((random_state.rand(*coarse_shape) * 2 - 1), sigma=1.0, mode="constant", cval=0) * alpha
    dy_coarse = gaussian_filter((random_state.rand(*coarse_shape) * 2 - 1), sigma=1.0, mode="constant", cval=0) * alpha
    dz_coarse = gaussian_filter((random_state.rand(*coarse_shape) * 2 - 1), sigma=1.0, mode="constant", cval=0) * alpha
    
    # Interpolate to the original volume shape
    zoom_factors = [shape[i] / coarse_shape[i] for i in range(3)]
    dx = ndimage.zoom(dx_coarse, zoom_factors, order=1)
    dy = ndimage.zoom(dy_coarse, zoom_factors, order=1)
    dz = ndimage.zoom(dz_coarse, zoom_factors, order=1)
    
    x, y, z = np.meshgrid(np.arange(shape[0]), np.arange(shape[1]), np.arange(shape[2]), indexing='ij')
    indices = np.reshape(x+dx, (-1, 1)), np.reshape(y+dy, (-1, 1)), np.reshape(z+dz, (-1, 1))
    
    distorted_image = map_coordinates(image, indices, order=1, mode='reflect').reshape(shape)
    distorted_mask = map_coordinates(mask, indices, order=0, mode='reflect').reshape(shape)
    return distorted_image, distorted_mask

if __name__ == '__main__':
    # Collect all cases
    all_dirs = sorted([d for d in os.listdir('.') if os.path.isdir(d) and (d.startswith('Case_N') or d.startswith('Case_P'))])
    normal_cases = [d for d in all_dirs if 'Case_N' in d]
    path_cases = [d for d in all_dirs if 'Case_P' in d]

    print(f"Found {len(normal_cases)} normal cases and {len(path_cases)} pathological cases. Total = {len(all_dirs)}")

    # Stratified split
    # 70% Train, 15% Val, 15% Test
    random.seed(42)
    random.shuffle(normal_cases)
    random.shuffle(path_cases)

    def split_list(lst, tr_pct=0.7, val_pct=0.15):
        n = len(lst)
        tr_len = int(round(n * tr_pct))
        val_len = int(round(n * val_pct))
        
        train = lst[:tr_len]
        val = lst[tr_len:tr_len+val_len]
        test = lst[tr_len+val_len:]
        return train, val, test

    n_train, n_val, n_test = split_list(normal_cases)
    p_train, p_val, p_test = split_list(path_cases)

    train_cases = sorted(n_train + p_train)
    val_cases = sorted(n_val + p_val)
    test_cases = sorted(n_test + p_test)

    print(f"Split results:")
    print(f"  Train: {len(train_cases)} cases ({len(n_train)} N, {len(p_train)} P)")
    print(f"  Val:   {len(val_cases)} cases ({len(n_val)} N, {len(p_val)} P)")
    print(f"  Test:  {len(test_cases)} cases ({len(n_test)} N, {len(p_test)} P)")

    # Save split details
    with open('Dataset/dataset_split.txt', 'w') as f:
        f.write(f"TRAIN:\n{','.join(train_cases)}\n\n")
        f.write(f"VAL:\n{','.join(val_cases)}\n\n")
        f.write(f"TEST:\n{','.join(test_cases)}\n\n")

    # Process and save
    demo_case = 'Case_P001' # We will use this case for the visualization demo
    demo_data = {}

    for case in all_dirs:
        img_path = f"{case}/Images/{case}.nii.gz"
        mask_path = f"{case}/Contours/{case}.nii.gz"
        
        # Load NIfTI
        img_nii = nib.load(img_path)
        mask_nii = nib.load(mask_path)
        
        img_data = img_nii.get_fdata()
        mask_data = mask_nii.get_fdata()
        zooms = img_nii.header.get_zooms()
        
        # Store for demo before processing
        if case == demo_case:
            demo_data['original_img'] = img_data.copy()
            demo_data['original_mask'] = mask_data.copy()
            demo_data['zooms'] = zooms
            
        # 1. Resample to uniform spacing (1.5 x 1.5 x 10.0)
        img_res = resample_volume(img_data, zooms, target_spacing=(1.5, 1.5, 10.0), order=3)
        mask_res = resample_volume(mask_data, zooms, target_spacing=(1.5, 1.5, 10.0), order=0)
        
        # Store for demo after resampling
        if case == demo_case:
            demo_data['resampled_img'] = img_res.copy()
            demo_data['resampled_mask'] = mask_res.copy()
            
        # 2. Normalize image intensities
        img_norm = normalize_volume(img_res)
        
        # Store for demo after normalization
        if case == demo_case:
            demo_data['normalized_img'] = img_norm.copy()
            
        # 3. Resize to fixed volume shape (128, 128, 8)
        img_final = resize_volume(img_norm, target_shape=(128, 128, 8), order=3)
        mask_final = resize_volume(mask_res, target_shape=(128, 128, 8), order=0)
        
        # Store for demo after resizing
        if case == demo_case:
            demo_data['resized_img'] = img_final.copy()
            demo_data['resized_mask'] = mask_final.copy()
            
        # 4. Label mapping
        # 0 -> 0, 1 -> 1, 2 -> 2, 3 -> 3, 4 -> 3
        mask_mapped = np.zeros_like(mask_final, dtype=np.uint8)
        mask_mapped[mask_final == 1] = 1 # LV cavity
        mask_mapped[mask_final == 2] = 2 # Myocardium
        mask_mapped[mask_final == 3] = 3 # Infarction -> Blockage
        mask_mapped[mask_final == 4] = 3 # No-reflow -> Blockage
        
        # Determine split folder
        if case in train_cases:
            split_folder = 'Dataset/train'
        elif case in val_cases:
            split_folder = 'Dataset/val'
        else:
            split_folder = 'Dataset/test'
            
        # Save processed numpy arrays
        np.savez_compressed(f"{split_folder}/{case}.npz", image=img_final, mask=mask_mapped, spacing=np.array([1.5, 1.5, 10.0]))
        print(f"Processed and saved {case} to {split_folder} (shape: {img_final.shape})")

    # Generate visualization demo for Preprocessing
    print("Generating preprocessing pipeline visualization...")

    # Retrieve demo case data
    orig_img = demo_data['original_img']
    orig_mask = demo_data['original_mask']
    norm_img = demo_data['normalized_img']
    resized_img = demo_data['resized_img']
    resized_mask = demo_data['resized_mask']

    # Select a middle slice for visualization
    mid_slice_orig = orig_img.shape[2] // 2
    mid_slice_final = resized_img.shape[2] // 2

    # Apply augmentations on resized demo
    rot_img, rot_mask = rotate_volume(resized_img, resized_mask, angle_range=(15, 15))
    flip_img, flip_mask = flip_volume(resized_img, resized_mask) # Random but let's just do it
    scale_img, scale_mask = scale_volume(resized_img, resized_mask, scale_range=(1.1, 1.1))
    elastic_img, elastic_mask = elastic_deformation(resized_img, resized_mask, alpha=20, sigma=4)

    # Map labels for resized_mask to 4-class for plotting
    def map_labels_only(m):
        out = np.zeros_like(m)
        out[m == 1] = 1
        out[m == 2] = 2
        out[m == 3] = 3
        out[m == 4] = 3
        return out

    # Set up matplotlib style (sleek dark mode)
    plt.style.use('dark_background')
    fig, axes = plt.subplots(2, 4, figsize=(20, 10), dpi=300)

    # Colors: 0: dark gray, 1: vibrant blue, 2: vibrant green, 3: vibrant red
    cmap_mask = plt.cm.colors.ListedColormap(['#1E1E1E', '#007ACC', '#4CAF50', '#E81123'])

    # Row 1: Pipeline Steps
    # 1. Original Image
    axes[0, 0].imshow(orig_img[:, :, mid_slice_orig], cmap='gray')
    axes[0, 0].set_title("1. Original Slice\n(Cardiac MRI)", color='#007ACC', fontsize=14, fontweight='bold')
    axes[0, 0].axis('off')

    # 2. Intensity Normalization
    axes[0, 1].imshow(norm_img[:, :, norm_img.shape[2]//2], cmap='gray')
    axes[0, 1].set_title("2. Normalized (Z-score)\n(Contrast Enhanced)", color='#007ACC', fontsize=14, fontweight='bold')
    axes[0, 1].axis('off')

    # 3. Resized Mask overlay on Resized Image
    axes[0, 2].imshow(resized_img[:, :, mid_slice_final], cmap='gray')
    axes[0, 2].imshow(map_labels_only(resized_mask[:, :, mid_slice_final]), cmap=cmap_mask, alpha=0.5)
    axes[0, 2].set_title("3. Resized Shape (128x128x8)\n+ GT Labels Overlay", color='#007ACC', fontsize=14, fontweight='bold')
    axes[0, 2].axis('off')

    # 4. Mapped Target Classes
    # Show the mask alone to demonstrate target labels
    m_mapped = map_labels_only(resized_mask[:, :, mid_slice_final])
    im = axes[0, 3].imshow(m_mapped, cmap=cmap_mask)
    axes[0, 3].set_title("4. Target Segmentation\n(4 Classes)", color='#007ACC', fontsize=14, fontweight='bold')
    axes[0, 3].axis('off')
    # Add legend
    colors = ['#1E1E1E', '#007ACC', '#4CAF50', '#E81123']
    labels = ['Background', 'LV Cavity', 'Myocardium', 'Blockage (Inf+NR)']
    patches = [plt.plot([],[], marker="s", ms=10, ls="", color=colors[i], label=labels[i])[0] for i in range(4)]
    axes[0, 3].legend(handles=patches, loc='lower right', facecolor='black', edgecolor='#333333', fontsize=10)

    # Row 2: Augmentation Examples
    # 1. Rotation Augmentation
    axes[1, 0].imshow(rot_img[:, :, mid_slice_final], cmap='gray')
    axes[1, 0].imshow(map_labels_only(rot_mask[:, :, mid_slice_final]), cmap=cmap_mask, alpha=0.4)
    axes[1, 0].set_title("Augmentation: Rotation\n(+15 Degrees)", color='#4CAF50', fontsize=14, fontweight='bold')
    axes[1, 0].axis('off')

    # 2. Flipping Augmentation
    axes[1, 1].imshow(flip_img[:, :, mid_slice_final], cmap='gray')
    axes[1, 1].imshow(map_labels_only(flip_mask[:, :, mid_slice_final]), cmap=cmap_mask, alpha=0.4)
    axes[1, 1].set_title("Augmentation: Random Flipping\n(Horizontal/Vertical)", color='#4CAF50', fontsize=14, fontweight='bold')
    axes[1, 1].axis('off')

    # 3. Scaling Augmentation
    axes[1, 2].imshow(scale_img[:, :, mid_slice_final], cmap='gray')
    axes[1, 2].imshow(map_labels_only(scale_mask[:, :, mid_slice_final]), cmap=cmap_mask, alpha=0.4)
    axes[1, 2].set_title("Augmentation: Scaling\n(1.1x Zoom In)", color='#4CAF50', fontsize=14, fontweight='bold')
    axes[1, 2].axis('off')

    # 4. Elastic Deformation Augmentation
    axes[1, 3].imshow(elastic_img[:, :, mid_slice_final], cmap='gray')
    axes[1, 3].imshow(map_labels_only(elastic_mask[:, :, mid_slice_final]), cmap=cmap_mask, alpha=0.4)
    axes[1, 3].set_title("Augmentation: Elastic\nDeformation (Local Grid)", color='#4CAF50', fontsize=14, fontweight='bold')
    axes[1, 3].axis('off')

    plt.tight_layout()
    fig.savefig('Preprocessing/preprocessing_pipeline.png', bbox_inches='tight', facecolor='black')
    fig.savefig('ThesisFigures/preprocessing_pipeline.png', bbox_inches='tight', facecolor='black', dpi=300)
    plt.close(fig)

    print("Preprocessing pipeline completed and figures saved successfully!")
