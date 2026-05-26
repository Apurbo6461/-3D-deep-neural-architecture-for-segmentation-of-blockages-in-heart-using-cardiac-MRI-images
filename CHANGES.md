# Cardiac MRI Segmentation — Bug Fixes & ResAtt Model Enhancements

**Date:** 2026-05-25  
**Files Modified:** `evaluate.py`, `evaluate1.py`, `train.py`, `models.py`

---

## 🐛 Bug #1: Wrong Checkpoint Filenames (CRITICAL)

### Symptom
3D U-Net and V-Net produced **noisy, garbage segmentation** outputs (scattered random predictions across the entire image), while the ResAtten 3D U-Net worked correctly.

### Root Cause
The **evaluation scripts** (`evaluate.py` and `evaluate1.py`) were loading checkpoint files with **incorrect filenames** that didn't match what the training script actually saved.

The training script (`train.py`) generates checkpoint filenames using:
```python
best_model_path = f"Training/{model_name.lower().replace('-', '').replace(' ', '')}_best.pth"
```

This produces:
| Model Name | Training saves as | Evaluation tried to load |
|---|---|---|
| `3D U-Net` | `3dunet_best.pth` ✅ | `unet3d_best.pth` ❌ |
| `ResAtten 3D U-Net` | `resatten3dunet_best.pth` ✅ | `resatten3dunet_best.pth` ✅ |
| `V-Net` | `vnet_best.pth` ✅ | `vnet3d_best.pth` ❌ |

Since the filenames didn't match, `os.path.exists(path)` returned `False`, and the evaluation silently fell through to using **randomly initialized weights** — which is exactly why the outputs looked like noise.

### Fix Applied
**Files:** `evaluate.py` (lines 149–153), `evaluate1.py` (lines 148–152)

```diff
 model_paths = {
-    "3D U-Net": "Training/unet3d_best.pth",
+    "3D U-Net": "Training/3dunet_best.pth",
     "ResAtten 3D U-Net": "Training/resatten3dunet_best.pth",
-    "V-Net": "Training/vnet3d_best.pth"
+    "V-Net": "Training/vnet_best.pth"
 }
```

---

## 🐛 Bug #2: Artificially Inflated Dice Scores

### Symptom
All three models showed **similar dice scores** despite 3D U-Net and V-Net producing garbage predictions. This masked the checkpoint loading bug.

### Root Cause
The `calculate_metrics()` function returned **1.0 (perfect score)** whenever both prediction and ground truth had zero voxels for a class:

```python
dice = ... if (sum_p + sum_g) > 0 else 1.0  # Returns 1.0 when class absent
```

**Why this inflates scores:**
- Class 3 (Blockage/Infarction) is absent in all Normal cases (~50% of test data)
- When both pred and GT have zero blockage voxels → Dice = 1.0 automatically
- These perfect 1.0 scores dominate the average, making all models look similar
- Even random-weight models get the same 1.0 boost from empty classes

### Fix Applied
**Files:** `evaluate.py`, `evaluate1.py`, `train.py`

```diff
 # Dice
-dice = ... if (sum_p + sum_g) > 0 else 1.0
+dice = ... if (sum_p + sum_g) > 0 else float('nan')
 # IoU
-iou = ... if (sum_p + sum_g) > 0 else 1.0
+iou = ... if (sum_p + sum_g) > 0 else float('nan')
 # Precision
-precision = ... if sum_p > 0 else (1.0 if sum_g == 0 else 0.0)
+precision = ... if sum_p > 0 else (float('nan') if sum_g == 0 else 0.0)
 # Recall
-recall = ... if sum_g > 0 else 1.0
+recall = ... if sum_g > 0 else float('nan')
```

All metric averaging now uses `np.nanmean()` instead of `np.mean()` to properly exclude absent classes.

---

## ✨ ResAtt Model Enhancements (Polish)

### 1. Squeeze-and-Excitation (SE) Block in Bottleneck
**File:** `models.py` — New `SqueezeExcite3D` class

Added a channel attention mechanism at the bottleneck (bridge) that:
- Performs global average pooling to capture global context
- Learns channel-wise importance weights via a small MLP
- Recalibrates feature maps by scaling each channel accordingly

This helps the model focus on the most informative feature channels.

```python
class SqueezeExcite3D(nn.Module):
    def __init__(self, channels, reduction=4):
        ...
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool3d(1),
            nn.Flatten(),
            nn.Linear(channels, mid),
            nn.ReLU(inplace=True),
            nn.Linear(mid, channels),
            nn.Sigmoid()
        )
```

### 2. Dropout Regularization in Decoder
**File:** `models.py` — `ResBlock3D` now accepts `dropout_rate` parameter

Added `Dropout3d` in decoder residual blocks to reduce overfitting:
- `dec3`: 10% dropout
- `dec2`: 10% dropout  
- `dec1`: 5% dropout (lighter near output)

### 3. Deep Supervision
**File:** `models.py` — `ResAttenUNet3D` forward method

During training, the model produces **3 outputs** instead of 1:
- **Main output** (full resolution, 128×128×8)
- **Auxiliary output from dec2** (64×64×4, upsampled for loss)
- **Auxiliary output from dec3** (32×32×2, upsampled for loss)

This provides stronger gradient signal to early encoder layers, improving convergence. During evaluation, only the main output is returned.

### 4. Class-Weighted Cross Entropy Loss
**File:** `train.py` — `DiceCELoss` now accepts `class_weights`

Added class weights to handle severe class imbalance:
- Background (class 0): weight 0.1 (heavily dominant, downweighted)
- LV Cavity (class 1): weight 1.0
- Myocardium (class 2): weight 1.0
- Blockage (class 3): weight 2.0 (rare class, upweighted)

### 5. Cosine Annealing Learning Rate Schedule
**File:** `train.py`

Replaced fixed learning rate with cosine annealing:
- Start: 1e-4
- End: 1e-6
- Smoothly decays over the training epochs for better convergence

### 6. Deep Supervision Loss Handling
**File:** `train.py` — Training loop

When the model returns deep supervision outputs during training:
- Main loss weight: 1.0
- Auxiliary dec2 loss weight: 0.4
- Auxiliary dec3 loss weight: 0.2

Auxiliary outputs are interpolated to full resolution before computing loss.

---

## 🔧 Compatibility: Flexible Weight Loading

**Files:** `evaluate.py`, `evaluate1.py`

Changed `load_state_dict(weights)` to `load_state_dict(weights, strict=False)` so that:
- Existing checkpoints can be loaded into the polished ResAtt model
- New layers (SE block, deep supervision heads) are initialized randomly
- After retraining, all layers will be properly saved and loaded

---

## 📋 Summary of All Modified Files

| File | Changes |
|---|---|
| `models.py` | Added SE block, Dropout, Deep Supervision to ResAtt; updated test block |
| `train.py` | Class weights, cosine annealing, deep supervision loss, NaN metrics, nanmean |
| `evaluate.py` | Fixed checkpoint paths, NaN metrics, nanmean, strict=False loading |
| `evaluate1.py` | Fixed checkpoint paths, NaN metrics, nanmean, strict=False loading |

---

## ⚠️ Next Steps

1. **Re-run evaluation** (`python evaluate.py`) — 3D U-Net and V-Net should now show correct segmentation
2. **Retrain ResAtt model** (`python train.py`) to benefit from SE blocks, deep supervision, class weights, and cosine annealing
3. **Re-evaluate** after retraining to see the ResAtt performance advantage
