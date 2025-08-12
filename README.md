# Computational Pipeline for Axonal Tractography

This repository contains the full implementation of my MSc thesis project at the Technical University of Denmark (DTU):  
**"Computational Pipeline for Axonal Tractography"**.  
The goal of this project is to build a modular, high-performance pipeline for diffusion MRI (dMRI) tractography, enabling the reconstruction, segmentation, and quantitative comparison of white matter pathways using advanced spherical deconvolution models.

---

## 📜 Overview

The pipeline is designed to:
- Process multi-shell diffusion MRI data
- Estimate fiber orientation distributions (FODs) using:
  - **SH coefficients from microstructural diffusivities** (Pizzolato et al., 2023)
  - **Multi-Shell Multi-Tissue Constrained Spherical Deconvolution (MSMT-CSD)**
  - **Single-Shell Single-Tissue CSD (SSST-CSD)** as a baseline
- Perform probabilistic tractography using DIPY's **Parallel Transport Tractography (PTT)**
- Extract white matter bundles using **RecoBundles** and/or **Automated Fiber Quantification (AFQ)**
- Compute **BUAN shape similarity scores** for model comparison

---

## Note 
The preprocessing.py file meant to create a white matter segmentation, necessary to define the stopping criterion and seeding in the reconstruction (tractography) algorithm, was not used for the final project. 
The WM mask was instead built as result of a corrosion operation between a whole-brain segmentation (built with the NN based software HDbet) and a properly thresholded WM mask built from the volume fractions file of the patients. 



