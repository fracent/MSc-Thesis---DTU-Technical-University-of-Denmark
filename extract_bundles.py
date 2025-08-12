import numpy as np
import os
from glob import glob

from dipy.align.streamlinear import whole_brain_slr
from dipy.data import fetch_bundle_atlas_hcp842, get_bundle_atlas_hcp842
from dipy.io.stateful_tractogram import Space, StatefulTractogram
from dipy.io.streamline import load_trk, save_trk
from dipy.io.utils import create_tractogram_header
from dipy.segment.bundles import RecoBundles

def extract_selected_bundles(subject_tractogram, bundles_to_extract, output_dir):
    print("[INFO] Extracting selected bundles...")
    bundles_to_extract = set(bundles_to_extract)

    os.makedirs(output_dir, exist_ok=True)

    # --- Load HCP842 atlas whole brain tractogram ---
    fetch_bundle_atlas_hcp842()
    result = get_bundle_atlas_hcp842()
    atlas_file = result[0] if isinstance(result, tuple) else result

    # --- Manually find all individual bundles ---
    bundles_dir = os.path.abspath(os.path.join(os.path.dirname(atlas_file), "..", "bundles"))
    bundle_files = glob(os.path.join(bundles_dir, "*.trk"))
    all_bundles_files = {
        os.path.splitext(os.path.basename(p))[0]: p
        for p in bundle_files
    }

    # --- Load the atlas and subject tractograms ---
    sft_atlas = load_trk(atlas_file, "same", bbox_valid_check=False)
    atlas_streamlines = sft_atlas.streamlines
    atlas_header = create_tractogram_header(atlas_file, *sft_atlas.space_attributes)

    sft_target = load_trk(subject_tractogram, "same", bbox_valid_check=False)
    target_streamlines = sft_target.streamlines
    target_header = create_tractogram_header(subject_tractogram, *sft_target.space_attributes)

    # --- SLR Registration ---
    print("[INFO] Performing SLR registration...")
    moved, transform, _, _ = whole_brain_slr(
        atlas_streamlines, target_streamlines, x0="affine", verbose=True, progressive=True
    )
    rb = RecoBundles(moved, verbose=True, rng=np.random.default_rng(42))

    # --- Extract each bundle ---
    for bundle_name, bundle_path in all_bundles_files.items():
        if bundle_name not in bundles_to_extract:
            continue

        print(f"[INFO] Processing {bundle_name}...")

        try:
            model_sft = load_trk(bundle_path, "same", bbox_valid_check=False)
            model_streamlines = model_sft.streamlines

            for i, (reduction_thr, pruning_thr) in enumerate([(15, 7), (20, 10), (25, 12)], start=1):
                recognized, labels = rb.recognize(
                    model_bundle=model_streamlines,
                    model_clust_thr=0.1,
                    reduction_thr=reduction_thr,
                    pruning_thr=pruning_thr,
                    reduction_distance="mdf",
                    pruning_distance="mdf",
                    slr=True,
                )
                #rec_path = os.path.join(output_dir, f"{bundle_name}_rec_{i}.trk")
                org_path = os.path.join(output_dir, f"{bundle_name}_org_{i}.trk")
                
                #reco = StatefulTractogram(recognized, atlas_header, Space.RASMM)
                #save_trk(reco, rec_path, bbox_valid_check=False)

                reco = StatefulTractogram(sft_target.streamlines[labels], target_header, Space.RASMM)
                save_trk(reco, org_path, bbox_valid_check=False)

            refined, refined_labels = rb.refine(
                model_bundle=model_streamlines,
                pruned_streamlines=recognized,
                model_clust_thr=0.1,
                reduction_thr=15,
                pruning_thr=6,
                reduction_distance="mdf",
                pruning_distance="mdf",
                slr=True,
            )
            #rec_ref_path = os.path.join(output_dir, f"{bundle_name}_rec_refine.trk")
            org_ref_path = os.path.join(output_dir, f"{bundle_name}_org_refine.trk")

            #reco = StatefulTractogram(refined, atlas_header, Space.RASMM)
            #save_trk(reco, rec_ref_path, bbox_valid_check=False)

            reco = StatefulTractogram(sft_target.streamlines[refined_labels], target_header, Space.RASMM)
            save_trk(reco, org_ref_path, bbox_valid_check=False)

        except Exception as e:
            print(f"[WARNING] Failed to process {bundle_name}: {e}")

    print("[INFO] Bundle extraction completed.")
