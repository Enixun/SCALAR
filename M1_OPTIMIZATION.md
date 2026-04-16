# M1 MacBook Air Training Optimizations

## Changes Applied

### 1. **Enable Metal Performance Shaders (MPS)** ✅
- **What**: Updated device selection to use PyTorch's MPS backend on Apple Silicon
- **Impact**: ~5-10x faster than CPU training
- **Code**: Device now checks for MPS if CUDA unavailable
```python
# Device selection: CUDA → MPS (Apple Silicon) → CPU
if torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
```

### 2. **Optimized Hyperparameters for M1** ✅

| Parameter | Change | Reason |
|-----------|--------|--------|
| **Train Batch Size** | 16 → 8 | M1 has ~8-10GB unified memory; smaller batches prevent OOM |
| **Eval Batch Size** | 16 → 16 | Can afford this for evaluation-only pass |
| **Num Workers** | 4 → 2 | M1 has 4-8 cores; 2 workers prevents thread contention |
| **Epochs** | 5 → 3 | Early stopping prevents underfitting; faster iteration |
| **Precision** | N/A | Kept fp32 (MPS doesn't support fp16 well, M1 lacks bf16) |
| **pin_memory** | N/A | Set to False (no separate GPU memory on M1) |

### 3. **MPS-Specific Runtime Config** ✅
Added dedicated MPS configuration path in `_get_lm_runtime_config()`:
```python
if device.type == "mps":
    return {
        "train_batch_size": 8,
        "eval_batch_size": 16,
        "dataloader_num_workers": 2,
        "pin_memory": False,
        "pad_to_multiple_of": 8,
        # ... other optimizations
    }
```

### 4. **Updated Torch Runtime Config** ✅
- Added MPS-specific optimizations in `_configure_torch_runtime()`
- Sets deterministic mode and high precision for consistency

---

## Performance Expectations

**Before**: CPU training (very slow)
**After**: MPS acceleration → ~5-10x speedup
- ~3-5 hours with current settings (depending on dataset size)
- With K=2 folds and EPOCHS=3

**Further speedups possible** (see Optional Optimizations below)

---

## Optional Optimizations

### Option A: Faster Iteration (Recommended for development)
```python
K = 1              # Single fold instead of 2
EPOCHS = 2         # Further reduce epochs (with early stopping)
EARLY_STOP = 1     # Stricter early stopping
```
**Impact**: ~3-4x faster, but slightly less robust validation

### Option B: Memory-Constrained M1 (if you see OOM errors)
```python
# In _get_lm_runtime_config() MPS section:
"train_batch_size": 4,      # Further reduction
"eval_batch_size": 8,       # Reduce eval batch
"dataloader_num_workers": 1  # Single worker
```

### Option C: Larger Batches (if you have 16GB M1 Max/Pro)
```python
# In _get_lm_runtime_config() MPS section:
"train_batch_size": 16,     # Increase for faster training
"eval_batch_size": 32,
"dataloader_num_workers": 4
```

---

## Expected Training Time Comparison

| Config | Time | Settings |
|--------|------|----------|
| CPU (before) | 12-16 hours | Baseline |
| MPS (current) | 1.5-2 hours | K=2, EPOCHS=3, batch=8 |
| MPS Fast Dev | 30-45 min | K=1, EPOCHS=2, batch=8 |
| MPS (if OOM) | 2.5-3 hours | K=2, EPOCHS=3, batch=4 |

---

## Monitoring & Troubleshooting

### Check MPS is Active
Run this before training:
```python
import torch
print(f"MPS available: {torch.backends.mps.is_available()}")
print(f"MPS built: {torch.backends.mps.is_built()}")
print(f"Device: {torch.device('mps' if torch.backends.mps.is_available() else 'cpu')}")
```

### If you see OOM Errors
1. Try Option B (reduce batch sizes further)
2. Reduce EPOCHS to 2
3. Check Activity Monitor to see memory usage

### If MPS Not Being Used
Verify:
- PyTorch 1.12+ installed: `pip show torch` (check version)
- Run the check above
- Fallback to CPU if issues: no code changes needed, will auto-detect

---

## Recommendations

1. **Use these settings now** - all optimizations are applied
2. **Test a training run** - verify MPS is being used (watch GPU activity in Activity Monitor)
3. **If training is slow** - apply Option A (K=1, EPOCHS=2) for faster iteration
4. **If OOM errors** - try Option B (smaller batch sizes)
5. **Keep early stopping** - EARLY_STOP=2 is critical on M1 to prevent long runs

---

## PyTorch Requirements

Ensure you have PyTorch 1.12+ for MPS support:
```bash
# Install/upgrade PyTorch for M1
pip install --upgrade torch torchvision torchaudio
```

If issues persist, consider using PyTorch's nightly build for better MPS support.
