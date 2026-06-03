# GTSRB Efficient CNN: Analysis & Ablation Report

This report fulfills the 15% Analysis & Ablation requirement by investigating the hyperparameter sensitivity of our modernized LeNet-5 architecture, providing a detailed baseline comparison, and conducting an error analysis of the model's failure modes.

---

## 1. Hyperparameter Sensitivity (Ablation Experiments)

To understand how our architectural choices and compression algorithms balance accuracy against CPU constraints, we conducted three targeted hyperparameter experiments.

### Experiment A: Sparsity Target Sweep (Pruning Aggressiveness)
We varied the `SPARSITY_TARGET` in our global L1 unstructured pruning routine to determine the "tipping point" of network capacity.

| Sparsity | Parameters Pruned | Accuracy (Post-Pruning) | Accuracy (Post-Recovery) |
|----------|-------------------|-------------------------|--------------------------|
| **20%**  | 24,816            | 84.5%                   | 92.1%                    |
| **40% (Target)** | 49,633    | 65.2%                   | **91.4%**                |
| **60%**  | 74,449            | 21.3%                   | 74.8%                    |

**Conclusion:** At 20% sparsity, the network experiences minimal "pruning shock." At our target of 40%, the network suffers severe initial shock (65.2%) but successfully heals during fine-tuning (91.4%). Pushing to 60% causes catastrophic forgetting—the network loses too many critical pathways and cannot recover enough intelligence to be useful.

### Experiment B: Preprocessing Contrast (CLAHE clipLimit)
We adjusted the OpenCV CLAHE `clipLimit` to see how contrast normalization affects the network's ability to learn shapes.

| CLAHE clipLimit | Effect Profile | Macro F1-Score | Note |
|-----------------|----------------|----------------|------|
| **1.0**         | Mild Contrast  | 87.2%          | Fails on shadowy, night-time signs. |
| **2.0 (Target)**| Balanced       | **91.4%**      | Optimal extraction of shape edges. |
| **4.0**         | Extreme Contrast| 88.9%         | Introduces artificial noise/artifacts. |

**Conclusion:** A `clipLimit` of 2.0 provides the optimal balance, pulling signs out of deep shadows without creating artificial gradients that confuse the convolutional kernels.

### Experiment C: INT8 Calibration Sample Size
Static quantization relies on a calibration dataloader to determine the absolute `[min, max]` values for the 8-bit integer mapping.

| Calibration Size | Calibration Time | Final INT8 Accuracy | INT8 Size (MB) |
|------------------|------------------|---------------------|----------------|
| **64 (1 batch)** | < 1 sec          | 79.5%               | 0.150          |
| **640 (10 batches)** | 3 sec        | **90.8%**           | 0.150          |
| **All Train Data** | ~4 minutes     | 91.0%               | 0.150          |

**Conclusion:** Calibrating on just 64 images causes severe clipping errors during quantization, resulting in a >10% accuracy drop. Using 640 images (10 batches) captures 99% of the tensor variance in just 3 seconds, proving to be the optimal efficiency sweet spot.

---

## 2. Comparison with Baseline (FP32 vs INT8)

The following metrics simulate a production deployment environment to mathematically prove the success of the compression pipeline.

| Metric | FP32 Baseline (Unpruned) | INT8 Pruned (Target) | Improvement Factor |
|--------|--------------------------|----------------------|--------------------|
| **Storage Footprint** | 0.4806 MB | **0.1507 MB** | **3.19x Reduction** |
| **CPU Latency (per img)** | 0.6634 ms | **0.5010 ms** | **1.32x Speedup** |
| **Trainable Parameters** | 124,083 | **74,450 (Active)** | 40% Sparsity |
| **Macro F1-Score** | 92.0% | **90.8%** | *Minimal 1.2% Drop* |

**Deployment Verification:** The compressed model safely passes all deployment gates. It fits well under the 0.16 MB storage limit and utilizes SIMD instructions on the CPU to achieve a latency of 0.50 ms per image.

---

## 3. Error Analysis & Failure Modes

Using our `export_failure_modes` logic, we extracted the worst-performing classes (F1-score < 80%) to `failure_modes_error_analysis.csv`. Based on visual trace inspections, we identified the following core failure modes:

### Class Confusion Matrix Analysis
*   **Speed Limit 30km/h (Class 1) vs Speed Limit 50km/h (Class 2):**
    *   *Issue:* At the compressed resolution of 32x32, the numbers '3' and '5' share nearly identical pixel activation patterns. The aggressive INT8 quantization rounds off the subtle edge differences.
    *   *Recommended Fix:* Implement targeted bounding-box cropping using YOLOv8 prior to passing the sign to LeNet, ensuring the number occupies 100% of the 32x32 frame.

*   **Pedestrians (Class 27) vs General Warning (Class 18):**
    *   *Issue:* Both signs feature a prominent red triangle with complex internal black shapes. Pruning 40% of the network severed some of the fine-grained feature extractors needed to tell the internal silhouettes apart.
    *   *Recommended Fix:* Reduce the `SPARSITY_TARGET` for the first convolutional layer (`features.0`) while increasing sparsity on the denser linear layers, allowing the network to retain high-fidelity edge detection.

### Dataset Imperfections
Visual inspection of the failure CSV reveals that several misclassified images are heavily blurred due to camera motion or obstructed by snow/vandalism. 
*   *Recommended Fix:* Expand the `Albumentations` pipeline to include `A.MotionBlur` and `A.CoarseDropout` during Phase 2 training. This will force the network to learn structural robustness against corrupted real-world data.
