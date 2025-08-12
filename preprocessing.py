# preprocessing.py

import numpy as np
from dipy.io.image import load_nifti, save_nifti
from dipy.segment.mask import median_otsu

def run_preprocessing(input_volume, output_mask):
    print("[INFO] Running preprocessing...")

    data, affine = load_nifti(input_volume)
    print("[INFO - Preprocessing] DWI data loaded with shape:", data.shape)

    # Apply median_otsu to extract brain mask
    print("[INFO - Preprocessing] Estimating white matter mask using median_otsu...")
    masked_data, mask = median_otsu(data, vol_idx=range(10, 50), median_radius=2, numpass=1)

    # Save the generated mask
    save_nifti(output_mask, mask.astype(np.uint8), affine)  #before np.float32
    print(f"[INFO - Preprocessing] White matter mask saved to {output_mask}")
