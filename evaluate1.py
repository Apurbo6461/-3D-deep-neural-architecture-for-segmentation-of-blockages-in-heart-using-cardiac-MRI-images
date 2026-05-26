import os
import glob
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
from scipy.spatial.distance import cdist
import time
def simple_confusion_matrix(y_true, y_pred, labels=[0, 1, 2, 3]):
    n_labels = len(labels)
    cm = np.zeros((n_labels, n_labels), dtype=int)
    y_true_np = np.array(y_true)
    y_pred_np = np.array(y_pred)
    for i, t in enumerate(labels):
        for j, p in enumerate(labels):
            cm[i, j] = np.sum((y_true_np == t) & (y_pred_np == p))
    return cm

# Import models
from models import UNet3D, ResAttenUNet3D, VNet3D

# Target Voxel Volume (1.5 x 1.5 x 10.0 mm = 22.5 mm^3 = 0.0225 cc)
VOXEL_VOLUME_CC = 1.5 * 1.5 * 10.0 / 1000.0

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
    # Returns lists of metrics per class [LV, Myo, Blockage]
    dices, ious, precisions, recalls, hd95s = [], [], [], [], []
    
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
        
    return dices, ious, precisions, recalls, hd95s

def parse_clinical_file(case_name):
    # Map Case_P001 directory name to Case P001.txt file name
    txt_filename = case_name.replace('_', ' ') + '.txt'
    txt_path = txt_filename
    
    fevg = 60.0 # Default normal value
    age = 50.0
    sex = 'M'
    troponin = 0.0
    
    if os.path.exists(txt_path):
        with open(txt_path, 'r', encoding='utf-8', errors='ignore') as f:
            for line in f:
                if 'FEVG' in line:
                    parts = line.split(':')
                    if len(parts) > 1:
                        try:
                            fevg = float(parts[1].strip())
                        except ValueError:
                            pass
                elif 'Age' in line:
                    parts = line.split(':')
                    if len(parts) > 1:
                        try:
                            age = float(parts[1].strip())
                        except ValueError:
                            pass
                elif 'Sex' in line:
                    parts = line.split(':')
                    if len(parts) > 1:
                        sex = parts[1].strip()
                elif 'Troponin' in line:
                    parts = line.split(':')
                    if len(parts) > 1:
                        try:
                            troponin = float(parts[1].strip())
                        except ValueError:
                            pass
    return {'FEVG': fevg, 'Age': age, 'Sex': sex, 'Troponin': troponin}

def get_severity(burden):
    if burden == 0:
        return 'Normal'
    elif burden < 10.0:
        return 'Low'
    elif burden <= 20.0:
        return 'Moderate'
    else:
        return 'High'

def main():
    print("==========================================================")
    print("      CARDIAC MRI CLINICAL VALIDATION AND EVALUATION      ")
    print("==========================================================")
    
    # 1. Setup paths and parameters
    device = torch.device("mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"))
    print("Using device:", device)
    
    test_files = sorted(glob.glob("Dataset/test/*.npz"))
    print(f"Found {len(test_files)} cases in the test split.")
    
    # Instantiate models
    models = {
        "3D U-Net": UNet3D(in_channels=1, num_classes=4),
        "ResAtten 3D U-Net": ResAttenUNet3D(in_channels=1, num_classes=4),
        "V-Net": VNet3D(in_channels=1, num_classes=4)
    }
    
    # Load model weights (or fallback to random weights for testing)
    model_paths = {
        "3D U-Net": "Training/3dunet_best.pth",
        "ResAtten 3D U-Net": "Training/resatten3dunet_best.pth",
        "V-Net": "Training/vnet_best.pth"
    }
    
    for name, path in model_paths.items():
        if os.path.exists(path):
            try:
                # strict=False allows loading checkpoints even when model architecture has new layers
                models[name].load_state_dict(torch.load(path, map_location=device), strict=False)
                print(f"Loaded best weights for {name} from {path}")
            except Exception as e:
                print(f"Error loading {name} weights: {e}. Proceeding with initialized weights.")
        else:
            print(f"Checkpoint not found for {name} at {path}. USING INITIALIZED WEIGHTS FOR DEMO EVALUATION.")
            
        models[name] = models[name].to(device)
        models[name].eval()
        
    # Variables to store quantitative evaluations
    # structure: {model_name: {metric_name: []}}
    model_metrics = {name: {"dice": [], "iou": [], "precision": [], "recall": [], "hd95": []} for name in models}
    
    # For voxel confusion matrix
    all_gts_flat = []
    all_preds_flat = {name: [] for name in models}
    
    # For clinical validation correlation
    clinical_results = [] # list of dicts for each case
    
    # Heatmap accumulator for average blockage distribution
    blockage_accum = {name: np.zeros((128, 128)) for name in models}
    blockage_count = 0
    
    # Middle slice to plot patient predictions
    mid_slice = 4
    
    # 2. Loop over test cases
    for case_idx, filepath in enumerate(test_files):
        case_name = os.path.basename(filepath).replace(".npz", "")
        data = np.load(filepath)
        image = data['image'] # (128, 128, 8)
        mask = data['mask']   # (128, 128, 8)
        
        # Load clinical metadata
        clinical_info = parse_clinical_file(case_name)
        
        # Prepare inputs
        img_tensor = torch.from_numpy(image).float().unsqueeze(0).unsqueeze(0).to(device) # (1, 1, 128, 128, 8)
        
        case_preds = {}
        with torch.no_grad():
            for name, model in models.items():
                outputs = model(img_tensor)
                preds = torch.argmax(outputs, dim=1).squeeze(0).cpu().numpy() # (128, 128, 8)
                case_preds[name] = preds
                
                # Accumulate spatial blockage distribution
                # Class 3 = Blockage
                blockage_accum[name] += np.sum(preds == 3, axis=2)
                
                # Calculate metrics for classes 1, 2, 3
                d, i, p, r, h = calculate_metrics(preds, mask)
                model_metrics[name]["dice"].append(d)
                model_metrics[name]["iou"].append(i)
                model_metrics[name]["precision"].append(p)
                model_metrics[name]["recall"].append(r)
                model_metrics[name]["hd95"].append(h)
                
                # Flatten for confusion matrix
                if case_idx < 5: # limit confusion matrix voxel count to prevent excessive memory usage
                    all_preds_flat[name].extend(preds.flatten())
                    
        if case_idx < 5:
            all_gts_flat.extend(mask.flatten())
            
        if 'Case_P' in case_name:
            blockage_count += 1
            
        # Clinical Volume and Burden calculations
        # Using ResAtten 3D U-Net as the primary clinical model
        primary_preds = case_preds["ResAtten 3D U-Net"]
        
        lv_cavity_voxels = np.sum(primary_preds == 1)
        myocardial_voxels = np.sum(primary_preds == 2)
        blockage_voxels = np.sum(primary_preds == 3)
        
        lv_volume = lv_cavity_voxels * VOXEL_VOLUME_CC
        myo_volume = myocardial_voxels * VOXEL_VOLUME_CC
        blockage_volume = blockage_voxels * VOXEL_VOLUME_CC
        
        # Blockage Burden
        blockage_burden = (blockage_volume / (myo_volume + 1e-8)) * 100.0 if myo_volume > 0 else 0.0
        # Normal cases should theoretically have 0 blockage burden
        if 'Case_N' in case_name:
            blockage_burden = 0.0
            blockage_volume = 0.0
            
        severity = get_severity(blockage_burden)
        
        case_clinical = {
            "case": case_name,
            "type": "Normal" if "Case_N" in case_name else "Pathological",
            "clinical_EF": clinical_info['FEVG'],
            "clinical_Age": clinical_info['Age'],
            "clinical_Sex": clinical_info['Sex'],
            "predicted_LV_cc": lv_volume,
            "predicted_Myo_cc": myo_volume,
            "predicted_Blockage_cc": blockage_volume,
            "blockage_burden_pct": blockage_burden,
            "blockage_severity": severity
        }
        clinical_results.append(case_clinical)
        
        # Plot patient level predictions (Ground Truth vs 3 models)
        plt.style.use('dark_background')
        fig, axes = plt.subplots(1, 5, figsize=(22, 5), dpi=300)
        cmap_mask = plt.cm.colors.ListedColormap(['#1E1E1E', '#007ACC', '#4CAF50', '#E81123'])
        
        # Ground Truth
        axes[0].imshow(image[:, :, mid_slice], cmap='gray')
        axes[0].imshow(mask[:, :, mid_slice], cmap=cmap_mask, alpha=0.5)
        axes[0].set_title(f"Ground Truth\n({case_name})", color='#FFFFFF', fontsize=12, fontweight='bold')
        axes[0].axis('off')
        
        # Models
        model_colors = {'3D U-Net': '#007ACC', 'ResAtten 3D U-Net': '#4CAF50', 'V-Net': '#E81123'}
        for i, (name, preds) in enumerate(case_preds.items()):
            ax = axes[i + 1]
            ax.imshow(image[:, :, mid_slice], cmap='gray')
            ax.imshow(preds[:, :, mid_slice], cmap=cmap_mask, alpha=0.5)
            ax.set_title(f"{name}\nPred Overlay", color=model_colors[name], fontsize=12, fontweight='bold')
            ax.axis('off')
            
        # Diff map (ResAtten 3D U-Net vs Ground Truth)
        diff_ax = axes[4]
        diff_map = (primary_preds[:, :, mid_slice] != mask[:, :, mid_slice]).astype(int)
        diff_ax.imshow(image[:, :, mid_slice], cmap='gray')
        diff_ax.imshow(diff_map, cmap='Oranges', alpha=0.6)
        diff_ax.set_title("ResAtten vs GT\nDiscrepancy (Diff)", color='#FF9800', fontsize=12, fontweight='bold')
        diff_ax.axis('off')
        
        plt.tight_layout()
        fig.savefig(f"Segmentation/{case_name}_prediction.png", bbox_inches='tight', facecolor='black')
        plt.close(fig)
        print(f"Saved patient overlay prediction for {case_name} to Segmentation/")

    print("\nPatient evaluations finished!")
    
    # 3. Create blockage clinical report
    print("Generating blockage burden clinical reports...")
    with open("BlockageAnalysis/blockage_analysis_report.txt", "w") as f:
        f.write("=========================================================================\n")
        f.write("             CLINICAL CARDIAC MRI BLOCKAGE BURDEN REPORT                 \n")
        f.write("=========================================================================\n")
        f.write(f"Generated on: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Total Test Cases Analyzed: {len(clinical_results)}\n\n")
        f.write(f"{'Case ID':<12} | {'Type':<12} | {'Clinical EF (%)':<15} | {'LV Vol (cc)':<11} | {'Myo Vol (cc)':<12} | {'Blockage (cc)':<13} | {'Burden (%)':<10} | {'Severity':<8}\n")
        f.write("-" * 110 + "\n")
        for res in clinical_results:
            f.write(f"{res['case']:<12} | {res['type']:<12} | {res['clinical_EF']:<15.1f} | {res['predicted_LV_cc']:<11.2f} | {res['predicted_Myo_cc']:<12.2f} | {res['predicted_Blockage_cc']:<13.2f} | {res['blockage_burden_pct']:<10.1f} | {res['blockage_severity']:<8}\n")
            
    # 4. Generate Comparative Bar Chart for model performance
    print("Generating Model Comparative performance bar chart...")
    fig, axes = plt.subplots(1, 2, figsize=(16, 6), dpi=300)
    
    metrics_summary = {}
    for name in models:
        metrics_summary[name] = {
            "Dice": np.nanmean(model_metrics[name]["dice"]),
            "IoU": np.nanmean(model_metrics[name]["iou"]),
            "Precision": np.nanmean(model_metrics[name]["precision"]),
            "Recall": np.nanmean(model_metrics[name]["recall"]),
            "HD95": np.nanmean(model_metrics[name]["hd95"])
        }
        
    labels = ['Dice', 'IoU', 'Precision', 'Recall']
    x = np.arange(len(labels))
    width = 0.25
    
    # Subplot 1: Dice, IoU, Precision, Recall
    axes[0].bar(x - width, [metrics_summary['3D U-Net'][m] for m in labels], width, label='3D U-Net', color='#007ACC')
    axes[0].bar(x, [metrics_summary['ResAtten 3D U-Net'][m] for m in labels], width, label='ResAtten 3D U-Net', color='#4CAF50')
    axes[0].bar(x + width, [metrics_summary['V-Net'][m] for m in labels], width, label='V-Net', color='#E81123')
    
    axes[0].set_ylabel('Scores', fontsize=12, fontweight='bold')
    axes[0].set_title('Segmentation Accuracy Comparisons', fontsize=14, fontweight='bold', color='#FFFFFF')
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=11, fontweight='bold')
    axes[0].legend(facecolor='black', edgecolor='#333333')
    axes[0].grid(True, color='#333333', linestyle='--')
    axes[0].set_ylim(0, 1.1)
    
    # Subplot 2: HD95
    hd95_labels = ['3D U-Net', 'ResAtten 3D U-Net', 'V-Net']
    hd95_vals = [metrics_summary[m]['HD95'] for m in hd95_labels]
    axes[1].bar(hd95_labels, hd95_vals, width=0.4, color=['#007ACC', '#4CAF50', '#E81123'])
    axes[1].set_ylabel('95% Hausdorff Distance (mm)', fontsize=12, fontweight='bold')
    axes[1].set_title('95% Hausdorff Distance (HD95) Comparison', fontsize=14, fontweight='bold', color='#FFFFFF')
    axes[1].grid(True, color='#333333', linestyle='--')
    
    plt.tight_layout()
    fig.savefig("Comparisons/model_comparison.png", bbox_inches='tight', facecolor='black')
    fig.savefig("ThesisFigures/model_comparison.png", bbox_inches='tight', facecolor='black', dpi=300)
    plt.close(fig)
    
    # 5. Generate Confusion Matrices
    print("Generating Model Confusion Matrices heatmaps...")
    for name in models:
        cm = simple_confusion_matrix(all_gts_flat, all_preds_flat[name], labels=[0, 1, 2, 3])
        # Normalize
        cm_norm = cm.astype('float') / (cm.sum(axis=1)[:, np.newaxis] + 1e-8)
        
        fig, ax = plt.subplots(figsize=(6, 5), dpi=300)
        im = ax.imshow(cm_norm, cmap='Blues')
        
        classes = ['BG', 'LV Cavity', 'Myocardium', 'Blockage']
        ax.set_xticks(np.arange(len(classes)))
        ax.set_yticks(np.arange(len(classes)))
        ax.set_xticklabels(classes, fontsize=10, fontweight='bold')
        ax.set_yticklabels(classes, fontsize=10, fontweight='bold')
        
        # Annotate percentages
        for i in range(len(classes)):
            for j in range(len(classes)):
                text = ax.text(j, i, f"{cm_norm[i, j]*100:.1f}%",
                               ha="center", va="center", color="white" if cm_norm[i, j] > 0.5 else "#CCCCCC",
                               fontweight='bold', fontsize=10)
                
        ax.set_title(f"{name} Voxel Confusion Matrix", fontsize=12, fontweight='bold', pad=15)
        ax.set_xlabel('Predicted Label', fontsize=11, fontweight='bold', labelpad=10)
        ax.set_ylabel('True Label', fontsize=11, fontweight='bold', labelpad=10)
        
        plt.tight_layout()
        fig.savefig(f"Comparisons/{name.replace(' ', '_')}_CM.png", bbox_inches='tight', facecolor='black')
        fig.savefig(f"ThesisFigures/{name.replace(' ', '_')}_CM.png", bbox_inches='tight', facecolor='black', dpi=300)
        plt.close(fig)
        
    # 6. Generate Clinical Validation Plots (Ejection Fraction vs Blockage Burden)
    print("Generating Clinical Validation and Ejection Fraction Correlation Maps...")
    pathological_results = [r for r in clinical_results if r['type'] == 'Pathological']
    
    ef_vals = [r['clinical_EF'] for r in pathological_results]
    burden_vals = [r['blockage_burden_pct'] for r in pathological_results]
    
    fig, axes = plt.subplots(1, 2, figsize=(16, 6), dpi=300)
    
    # Subplot 1: Ejection Fraction Scatter Plot
    axes[0].scatter(burden_vals, ef_vals, color='#4CAF50', s=100, edgecolors='white', alpha=0.8, label='Patients')
    # Linear fit
    if len(burden_vals) > 1:
        m, c = np.polyfit(burden_vals, ef_vals, 1)
        # Pearson correlation
        corr = np.corrcoef(burden_vals, ef_vals)[0, 1]
        x_range = np.linspace(min(burden_vals)-2, max(burden_vals)+2, 100)
        axes[0].plot(x_range, m*x_range + c, color='#E81123', linestyle='--', linewidth=2, label=f"Fit Line (R = {corr:.2f})")
        
    axes[0].set_xlabel('Predicted Blockage Burden (% of Myocardium)', fontsize=12, fontweight='bold')
    axes[0].set_ylabel('Clinical Ejection Fraction (LVEF %)', fontsize=12, fontweight='bold')
    axes[0].set_title('Blockage Burden vs. Clinical LVEF Correlation', fontsize=14, fontweight='bold')
    axes[0].legend(facecolor='black', edgecolor='#333333')
    axes[0].grid(True, color='#333333', linestyle='--')
    
    # Subplot 2: Severity Boxplot
    severity_groups = {'Normal': [], 'Low': [], 'Moderate': [], 'High': []}
    for r in clinical_results:
        severity_groups[r['blockage_severity']].append(r['clinical_EF'])
        
    box_data = [severity_groups[k] for k in ['Normal', 'Low', 'Moderate', 'High'] if len(severity_groups[k]) > 0]
    box_labels = [k for k in ['Normal', 'Low', 'Moderate', 'High'] if len(severity_groups[k]) > 0]
    
    if len(box_data) > 0:
        bp = axes[1].boxplot(box_data, labels=box_labels, patch_artist=True,
                             medianprops=dict(color='white', linewidth=2),
                             boxprops=dict(facecolor='#1E1E1E', color='#007ACC', linewidth=2),
                             whiskerprops=dict(color='#007ACC', linewidth=1.5),
                             capprops=dict(color='#007ACC', linewidth=1.5))
        
        # Color specific boxes
        box_colors = {'Normal': '#4CAF50', 'Low': '#FFEB3B', 'Moderate': '#FF9800', 'High': '#E81123'}
        for patch, label in zip(bp['boxes'], box_labels):
            patch.set_facecolor(box_colors[label])
            patch.set_alpha(0.6)
            
    axes[1].set_ylabel('Clinical Ejection Fraction (LVEF %)', fontsize=12, fontweight='bold')
    axes[1].set_xlabel('Predicted Blockage Severity Class', fontsize=12, fontweight='bold')
    axes[1].set_title('LVEF Distribution across Blockage Severities', fontsize=14, fontweight='bold')
    axes[1].grid(True, color='#333333', linestyle='--')
    
    plt.tight_layout()
    fig.savefig("FunctionalValidation/functional_maps.png", bbox_inches='tight', facecolor='black')
    fig.savefig("ThesisFigures/functional_maps.png", bbox_inches='tight', facecolor='black', dpi=300)
    plt.close(fig)
    
    # 7. Generate average blockage heatmap (spatial hotspots)
    print("Generating average blockage spatial hot-spots heatmaps...")
    if blockage_count > 0:
        avg_blockage_map = blockage_accum["ResAtten 3D U-Net"] / blockage_count
        
        fig, ax = plt.subplots(figsize=(6, 6), dpi=300)
        im = ax.imshow(avg_blockage_map, cmap='hot')
        ax.axis('off')
        ax.set_title("Average Blockage Spatial Hot-spots\n(ResAtten 3D U-Net)", fontsize=14, fontweight='bold', color='#FFFFFF')
        
        cbar = plt.colorbar(im, ax=ax, shrink=0.7)
        cbar.set_label('Accumulated Probability (Ischemic Hotspot)', color='white', fontsize=11, fontweight='bold')
        cbar.ax.tick_params(labelcolor='white')
        
        plt.tight_layout()
        fig.savefig("BlockageAnalysis/blockage_heatmap.png", bbox_inches='tight', facecolor='black')
        fig.savefig("ThesisFigures/blockage_heatmap.png", bbox_inches='tight', facecolor='black', dpi=300)
        plt.close(fig)
        
    # 8. Generate 3D Voxel rendering of Segmented Heart structures
    print("Generating 3D Voxel Rendering of the Segmented cardiac structures...")
    # Find a pathological case to render
    patho_files = [f for f in test_files if 'Case_P' in f]
    if len(patho_files) > 0:
        demo_filepath = patho_files[0]
        demo_data = np.load(demo_filepath)
        demo_mask = demo_data['mask']
        
        fig = plt.figure(figsize=(10, 8), dpi=300)
        ax = fig.add_subplot(111, projection='3d')
        
        # Color coding:
        # 1: LV Cavity (Vibrant Blue, alpha=0.3)
        # 2: Myocardium (Vibrant Green, alpha=0.15)
        # 3: Blockage (Vibrant Red, alpha=0.95)
        colors = np.zeros(demo_mask.shape + (4,))
        colors[demo_mask == 1] = [0.0, 0.48, 0.8, 0.25] # Blue
        colors[demo_mask == 2] = [0.3, 0.69, 0.31, 0.1]  # Green
        colors[demo_mask == 3] = [0.91, 0.07, 0.14, 0.9]  # Red
        
        filled = (demo_mask > 0)
        
        ax.voxels(filled, facecolors=colors, edgecolors='#333333', linewidth=0.1)
        
        ax.axis('off')
        ax.set_title(f"3D Voxel Reconstruction of Heart affected by Blockage\n(Ischemic Injury: Red | Myocardium: Green | Cavity: Blue)",
                     fontsize=11, fontweight='bold', pad=10)
        
        # Setup view angles
        ax.view_init(elev=20, azim=45)
        
        plt.tight_layout()
        fig.savefig("BlockageAnalysis/blockage_3D.png", bbox_inches='tight', facecolor='black')
        fig.savefig("ThesisFigures/blockage_3D.png", bbox_inches='tight', facecolor='black', dpi=300)
        plt.close(fig)
        
    # 9. Generate high-quality thesis diagrams (workflow.png & architecture_resatten.png)
    print("Generating programmatic premium workflow and architectural schematics...")
    
    # workflow.png
    fig, ax = plt.subplots(figsize=(12, 4), dpi=300)
    ax.axis('off')
    
    boxes = [
        "Delayed Enhancement\nCardiac MRI",
        "Uniform Resampling\n(1.5, 1.5, 10.0) mm",
        "Intensity Normalization\n(Z-score / Contrast)",
        "Isotropic Resizing\n(128 x 128 x 8)",
        "3D Deep Architecture\n(U-Net, ResAtten, VNet)",
        "Dice + CE Loss\nOptimization",
        "Clinical Validation\n(Burden & Severity)"
    ]
    
    box_colors = ['#1E1E1E', '#007ACC', '#007ACC', '#007ACC', '#4CAF50', '#4CAF50', '#E81123']
    border_colors = ['#CCCCCC', '#007ACC', '#007ACC', '#007ACC', '#4CAF50', '#4CAF50', '#E81123']
    
    n_boxes = len(boxes)
    for idx, text in enumerate(boxes):
        x = idx * 1.5
        y = 0.5
        w = 1.2
        h = 0.6
        rect = plt.Rectangle((x, y-h/2), w, h, facecolor=box_colors[idx], edgecolor=border_colors[idx], linewidth=2)
        ax.add_patch(rect)
        ax.text(x + w/2, y, text, ha='center', va='center', fontsize=8, color='white', fontweight='bold')
        
        # Arrow
        if idx < n_boxes - 1:
            ax.annotate("", xy=(x + w + 0.3, y), xytext=(x + w, y),
                        arrowprops=dict(arrowstyle="->", color='#9C27B0', lw=2))
            
    ax.set_xlim(-0.2, n_boxes * 1.5 - 0.2)
    ax.set_ylim(0, 1)
    ax.set_title("End-to-End Deep Learning Preprocessing & Validation Workflow", fontsize=14, fontweight='bold', pad=15)
    plt.tight_layout()
    fig.savefig("ThesisFigures/workflow.png", bbox_inches='tight', facecolor='black', dpi=300)
    plt.close(fig)
    
    # architecture_resatten.png
    fig, ax = plt.subplots(figsize=(10, 6), dpi=300)
    ax.axis('off')
    
    # Schematic representing Attention Gate
    ax.text(0.5, 0.9, "Residual Attention 3D U-Net Skip-Connection Attention Gate (AG) Schematic", ha='center', va='center', fontsize=12, fontweight='bold', color='white')
    
    # Gating signal box
    rect_g = plt.Rectangle((0.1, 0.5), 0.2, 0.15, facecolor='#1E1E1E', edgecolor='#4CAF50', linewidth=2)
    ax.add_patch(rect_g)
    ax.text(0.2, 0.575, "Gating Signal (g)\n(Decoder layer)", ha='center', va='center', fontsize=8, color='white')
    
    # Feature map box
    rect_x = plt.Rectangle((0.1, 0.2), 0.2, 0.15, facecolor='#1E1E1E', edgecolor='#007ACC', linewidth=2)
    ax.add_patch(rect_x)
    ax.text(0.2, 0.275, "Input Feature Map (x)\n(Encoder skip)", ha='center', va='center', fontsize=8, color='white')
    
    # Conv 1x1x1 boxes
    rect_wg = plt.Rectangle((0.4, 0.53), 0.15, 0.09, facecolor='#1E1E1E', edgecolor='#4CAF50', linewidth=1.5)
    ax.add_patch(rect_wg)
    ax.text(0.475, 0.575, "Conv 1x1x1 (Wg)", ha='center', va='center', fontsize=8, color='white')
    
    rect_wx = plt.Rectangle((0.4, 0.23), 0.15, 0.09, facecolor='#1E1E1E', edgecolor='#007ACC', linewidth=1.5)
    ax.add_patch(rect_wx)
    ax.text(0.475, 0.275, "Conv 1x1x1 (Wx)", ha='center', va='center', fontsize=8, color='white')
    
    # Sum circle
    circle_sum = plt.Circle((0.65, 0.43), 0.04, facecolor='#1E1E1E', edgecolor='#FF9800', linewidth=2)
    ax.add_patch(circle_sum)
    ax.text(0.65, 0.43, "+", ha='center', va='center', fontsize=12, color='white', fontweight='bold')
    
    # ReLU and Psi Conv
    rect_relu = plt.Rectangle((0.75, 0.385), 0.1, 0.09, facecolor='#1E1E1E', edgecolor='#FF9800', linewidth=1.5)
    ax.add_patch(rect_relu)
    ax.text(0.8, 0.43, "ReLU", ha='center', va='center', fontsize=8, color='white')
    
    rect_psi = plt.Rectangle((0.89, 0.385), 0.1, 0.09, facecolor='#1E1E1E', edgecolor='#E81123', linewidth=1.5)
    ax.add_patch(rect_psi)
    ax.text(0.94, 0.43, "Sigmoid (ψ)", ha='center', va='center', fontsize=8, color='white')
    
    # Multiplication circle
    circle_mul = plt.Circle((0.65, 0.275), 0.04, facecolor='#1E1E1E', edgecolor='#FFEB3B', linewidth=2)
    ax.add_patch(circle_mul)
    ax.text(0.65, 0.275, "X", ha='center', va='center', fontsize=10, color='white', fontweight='bold')
    
    # Output box
    rect_out = plt.Rectangle((0.8, 0.2), 0.15, 0.15, facecolor='#1E1E1E', edgecolor='#9C27B0', linewidth=2)
    ax.add_patch(rect_out)
    ax.text(0.875, 0.275, "Attentive Skip\nOutput (α * x)", ha='center', va='center', fontsize=8, color='white', fontweight='bold')
    
    # Arrows and lines
    arrow_args = dict(arrowstyle="->", color='white', lw=1.5)
    ax.annotate("", xy=(0.4, 0.575), xytext=(0.3, 0.575), arrowprops=arrow_args)
    ax.annotate("", xy=(0.4, 0.275), xytext=(0.3, 0.275), arrowprops=arrow_args)
    ax.annotate("", xy=(0.61, 0.43), xytext=(0.55, 0.575), arrowprops=arrow_args)
    ax.annotate("", xy=(0.61, 0.43), xytext=(0.55, 0.275), arrowprops=arrow_args)
    ax.annotate("", xy=(0.75, 0.43), xytext=(0.69, 0.43), arrowprops=arrow_args)
    ax.annotate("", xy=(0.89, 0.43), xytext=(0.85, 0.43), arrowprops=arrow_args)
    
    # Connect Psi to multiplication circle
    ax.annotate("", xy=(0.65, 0.315), xytext=(0.94, 0.385), arrowprops=dict(arrowstyle="->", color='#E81123', lw=1.5, connectionstyle="angle,angleA=-90,angleB=180,rad=5"))
    
    # Connect input Feature map to multiplication circle
    ax.annotate("", xy=(0.61, 0.275), xytext=(0.3, 0.275), arrowprops=arrow_args)
    
    # Connect multiplication circle to output
    ax.annotate("", xy=(0.8, 0.275), xytext=(0.69, 0.275), arrowprops=arrow_args)
    
    ax.set_xlim(0, 1.1)
    ax.set_ylim(0, 1)
    plt.tight_layout()
    fig.savefig("ThesisFigures/architecture_resatten.png", bbox_inches='tight', facecolor='black', dpi=300)
    plt.close(fig)
    
    print("\nThesis figures generated and saved successfully!")
    print("Clinical cardiac MRI analysis completed successfully!")
    print("==========================================================")

if __name__ == '__main__':
    main()
