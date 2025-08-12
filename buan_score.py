import os
import numpy as np
from dipy.io.streamline import load_trk
from dipy.segment.bundles import bundle_shape_similarity

def run_buan_score_evaluation(config):
    print("[INFO - BUAN] Running BUAN score evaluation...")

    buan_cfg = config["buan_scores"]
    dir_model1 = buan_cfg["input_dir_model1"]
    dir_model2 = buan_cfg["input_dir_model2"]
    output_dir = buan_cfg["output_dir"]
    output_file = buan_cfg["output_file"]
    file_suffixes = buan_cfg["file_suffixes"]
    threshold = buan_cfg.get("threshold", 5)
    clust_thr = buan_cfg.get("clust_thr", [0])

    bundle_names = config["bundles"]["bundles_to_extract"]
    scores = {}
    rng = np.random.default_rng()

    for bundle in bundle_names:
        for suffix in file_suffixes:
            filename = f"{bundle}{suffix}"
            path1 = os.path.join(dir_model1, filename)
            path2 = os.path.join(dir_model2, filename)

            if not os.path.exists(path1) or not os.path.exists(path2):
                print(f"[WARNING - BUAN] Missing files for {filename}, skipping.")
                continue

            sft1 = load_trk(path1, "same", bbox_valid_check=False)
            sft2 = load_trk(path2, "same", bbox_valid_check=False)

            try:
                score = bundle_shape_similarity(sft1.streamlines, sft2.streamlines, rng, clust_thr=clust_thr, threshold=threshold)
                key = f"{bundle}{suffix}"
                scores[key] = score
                print(f"BUAN score for {key}: {score:.3f}")
            except Exception as e:
                print(f"[ERROR - BUAN] Could not compute BUAN score for {filename}: {e}")

    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, output_file)
    with open(output_path, "w") as f:
        for bundle, score in scores.items():
            f.write(f"{bundle}: {score:.4f}\n")

    print("[INFO - BUAN] BUAN evaluation completed. Scores saved to:", output_path)
