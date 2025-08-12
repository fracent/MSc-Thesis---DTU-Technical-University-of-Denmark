import json
from tractography import run_tractography
from extract_bundles import extract_selected_bundles
from preprocessing import run_preprocessing
from buan_score import run_buan_score_evaluation

# Load full pipeline config
with open("pipeline_config.json") as f:
    config = json.load(f)

# Preprocessing
if config.get("preprocessing", {}).get("run", False):
    run_preprocessing(
        input_dwi=config["preprocessing"]["input_volume"],
        output_mask=config["preprocessing"]["output_mask"]
    )

# Tractography (PTT)
if config.get("tractography", {}).get("run", False):
    run_tractography(config["tractography"])
else:
    print("[INFO] Skipping tractography step.")

# Extract bundles
if config.get("bundles", {}).get("extract", False):
    extract_selected_bundles(
        subject_tractogram=config["tractography"]["output_trk"],
        bundles_to_extract=config["bundles"]["bundles_to_extract"],
        output_dir=config["bundles"].get("output_directory", None)
    )

# BUAN score evaluation
# before running this section ensure consistency in files/directories
# always check JSON file
if config.get("buan_scores", {}).get("run", False):
    run_buan_score_evaluation(config)
else:
    print("[INFO] Skipping BUAN score evaluation.")

print("\n[INFO] Full pipeline completed successfully.")
