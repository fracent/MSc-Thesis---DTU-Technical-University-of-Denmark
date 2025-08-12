import json
import numpy as np
from dipy.io.image import load_nifti
from dipy.io.gradients import read_bvals_bvecs
from dipy.io.stateful_tractogram import StatefulTractogram, Space
from dipy.io.streamline import save_trk
from dipy.data import default_sphere
from dipy.core.gradients import gradient_table, unique_bvals_tolerance
from dipy.reconst.csdeconv import ConstrainedSphericalDeconvModel, auto_response_ssst
from dipy.reconst.mcsd import (
    response_from_mask_msmt,
    MultiShellDeconvModel,
    multi_shell_fiber_response
)
from dipy.tracking.utils import seeds_from_mask
from dipy.tracking.stopping_criterion import BinaryStoppingCriterion
from dipy.tracking.tracker import ptt_tracking, probabilistic_tracking
from dipy.tracking.streamline import Streamlines
from nibabel import Nifti1Image


def run_tractography(config):
    sh_method = config.get("sh_method")
    dwi_file = config["dwi_file"]
    whole_brain_mask_file = config["mask_file"]
    WM_mask_file = config["WM_mask_file"]
    output_trk = config["output_trk"]
    sh_order = config.get("sh_order", 6)
    seed_density = config.get("seed_density", 2)
    fa_thr = config.get("fa_threshold", 0.7)
    roi_radii = config.get("roi_radii", 10)

    data, affine = load_nifti(dwi_file)
    mask, _ = load_nifti(WM_mask_file)
    whole_brain_mask, _ = load_nifti(whole_brain_mask_file)
    sc = BinaryStoppingCriterion(mask)
    seeds = seeds_from_mask(mask, affine, density=seed_density)
    print(f"[INFO - tractography] Loaded data. Seed count: {len(seeds)}")

    if sh_method == "SH":
        sh_coeff_file = config["sh_coeff_file"]
        sh_coeffs, _ = load_nifti(sh_coeff_file)
        print(f"[INFO - tractography] Using precomputed SH coefficients: {sh_coeffs.shape}")

        streamlines_generator = probabilistic_tracking(
            seeds,
            sc,
            affine,
            sh=sh_coeffs,
            random_seed=1,
            sphere=default_sphere,
            max_angle=20,
            step_size=0.5,
            nbr_threads=4
        )

    elif sh_method == "SSST":
        print("[INFO] Fitting SSST-CSD model...")
        bvals = np.loadtxt(config["bvals_file"])
        bvecs = np.loadtxt(config["bvecs_file"]).T
        gtab = gradient_table(bvals, bvecs)

        response, _ = auto_response_ssst(gtab, data, roi_radii=roi_radii, fa_thr=fa_thr)
        model = ConstrainedSphericalDeconvModel(gtab, response, sh_order)
        fit = model.fit(data, mask=whole_brain_mask)
        fod = fit.odf(default_sphere)

        streamlines_generator = probabilistic_tracking(
            seeds,
            sc,
            affine,
            sf=fod,
            random_seed=1,
            sphere=default_sphere,
            max_angle=20,
            step_size=0.5
        )

    elif sh_method == "MSMT":
        print("[INFO - tractography] Running MSMT-CSD model...")
        vf_data, _ = load_nifti(config["vf_file"])
        bvals = np.loadtxt(config["bvals_file"])
        bvecs = np.loadtxt(config["bvecs_file"]).T
        gtab = gradient_table(bvals, bvecs)

        wm_mask = vf_data[..., 2] > 0.5 
        gm_mask = vf_data[..., 1] > 0.5
        csf_mask = vf_data[..., 0] > 0.4
    

        response_wm, response_gm, response_csf = response_from_mask_msmt(
            gtab, data, wm_mask, gm_mask, csf_mask
        )

        ubvals = unique_bvals_tolerance(gtab.bvals)
        response_mcsd = multi_shell_fiber_response(
            sh_order_max=sh_order,
            bvals=ubvals,
            wm_rf=response_wm,
            gm_rf=response_gm,
            csf_rf=response_csf
        )

        model = MultiShellDeconvModel(gtab, response_mcsd, sh_order_max=sh_order)
        fit = model.fit(data, mask=whole_brain_mask)
        fod_sh = fit.shmcoeff

        streamlines_generator = probabilistic_tracking(
            seeds,
            sc,
            affine,
            sh=fod_sh,
            random_seed=1,
            sphere=default_sphere,
            max_angle=20,
            step_size=0.5
        )

    else:
        raise ValueError("[ERROR - tractography] 'sh_method' must be one of: 'SH', 'SSST', or 'MSMT'")

    # === Save tractogram ===
    print("[INFO - tractography] Saving tractogram...")
    streamlines = Streamlines(streamlines_generator)
    sft = StatefulTractogram(streamlines, Nifti1Image(data, affine), Space.RASMM)
    save_trk(sft, output_trk)
    print(f"[INFO - tractography] Tractogram saved: {output_trk}")
