# Revision material: "From Cloud to Edge" (Sensors, major revision, December 2026)

This folder holds the analyses added in the revision of the cloud-to-edge paper. Every table of the revised paper is generated from a file in `results/`.

## Manifest (`manifest/`)

| File | Content |
|---|---|
| `splits_v2.json` | For each of the 1119 scenes: frame number, road segment (frame gap ≤ 1, ≤ 5, ≤ 20), cross-fitting fold, and whether the scene has no scene of another fold within 20 frames. Also the scenes used for epoch selection in each fold. |
| `v1_deployed_partitions.json` | The exact training / validation partitions of the deployed students (seeds 42–44) and of the six further seeds. |
| `evaluated_scene_ids.json` | Scene and pothole identifiers of every evaluation in the paper: segmentation benchmark, both human panels, the human warning study, the judge runs and the timing benchmark; the five potholes without a cloud label. |

`SHA256SUMS` lists a checksum for every file in this folder.

## Inputs (`inputs/`)

Text and numbers only; the images are not in the repository (see the Data Availability Statement of the paper for access to the full dataset).

| File | Content |
|---|---|
| `paper2_full_assessments.json` | Assessment records of the local pipeline for all 1119 scenes: masks' geometric and positional features, the local severity grade with vote counts, risk scores. |
| `warnings_local_qwen3vl8b-FINAL.json` | Warnings of the reported system (prompt paragraph and grammar field, "L-PG") for all 1119 scenes, with the cloud system's warning stored beside each. |
| `warnings_local_qwen3vl8b-UNCON-SAMECORPUS.json` | Warnings of the unconstrained system ("L0") for the same records. |

## Scripts (`analyses/`)

| Script | Purpose | Output in `results/` |
|---|---|---|
| `a1_segments_and_folds.py` | Road segments and the grouped five-fold manifest | `manifest/splits_v2.json` |
| `a2_train_crossfit.py` | Cross-fitted students (90 models), held-out predictions | `v2_oof/` |
| `a5_v1_per_student_preds.py` | Per-student predictions of the deployed checkpoints | `v1_per_student_probs.json` |
| `a7_severity_eval.py` | Teacher agreement by partition, both human panels, cluster bootstrap, sensitivity | `severity_heldout_eval.json` |
| `a3_generate_arms.py` | Warnings with the prompt paragraph only (L-P) and the grammar field only (L-G) | `warnings_arm_L-P.json`, `warnings_arm_L-G.json` |
| `content_rules.py` | Content-coding rules, rule-based template, output guard | used by the scripts below |
| `a9_content_audit.py` | Coded content of all settings, factorial, identical-input subset, guard | `content_audit.json`, `warnings_arm_TPL.json`, `warnings_arm_L-PG_guarded.json` |
| `a14_export_content_codes.py` | Per-warning content codes of every system and setting | `content_codes.json` |
| `a10_llm_coder.py` | Model-based second coder | `llm_coder.json` |
| `a4_judges.py` | Gemini and Qwen judges on the 50 human-study scenes | `judge_human50_*.json` |
| `a6_human_and_judges.py` | Scene-level re-analysis of the human study; judges against humans | `human_round2_reanalysis.json` |
| `a8_benchmark.py` | Clean throughput and latency benchmark | `benchmark_clean.json` |
| `a12_anonymise_ratings.py` | Anonymised ratings | `human_ratings_round2_anonymised.csv` |
| `a11_figures.py`, `a13_scene_id_lists.py` | Figures; scene-identifier lists | |

The scripts were run on one workstation; the root path at the top of each script must be set to the location of the repository and the data. Environments: `paper2` (PyTorch 2.7.1) for training and analysis, `vllm` (vLLM 0.11.0, PyTorch 2.8.0) for generation.

## Notes

- The **deployed** students (release `v2.0-paper2`) produced the released corpus and all warnings. The **cross-fitted** students exist only to estimate held-out performance; their checkpoints are not stored, and training is deterministic.
- `docs/rater_instructions.pdf` is the instruction document of the human warning study.
- Ratings are anonymised: R1 and R2 are the two researchers, R3 is the everyday driver. The raters' own workbooks are not released; the scripts that read them (`a6`, `a12`) refer to them by these labels.
- `docs/rater_instructions.pdf` was written for the pilot round and still carries its header (49 scenes); the workbook of the main study contained the 50 study scenes.
