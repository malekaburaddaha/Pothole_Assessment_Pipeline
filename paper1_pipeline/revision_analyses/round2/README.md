# Paper 1: analyses added in the second revision

These scripts produced the results added in the second revision of *Pothole Risk Assessment with Geometrically Grounded Vision Language Models* (IEEE Access, under review). Their outputs are in `results/`.

## Run from the released data alone

```bash
python paper1_pipeline/revision_analyses/round2/matched_preference_analysis.py  # Sec. VI-C, Table 16
python paper1_pipeline/revision_analyses/round2/risk_error_propagation.py       # Sec. VI-E, Table 17
python paper1_pipeline/revision_analyses/round2/urgency_transition_labels.py    # Sec. V-A/V-B label counts
python paper1_pipeline/revision_analyses/round2/config_effect_image_only.py     # Sec. VI-C, configuration effect
python paper1_pipeline/revision_analyses/round2/figures_5_6.py                  # Figs. 5 and 6
```

| Script | Paper | Reproduces |
|---|---|---|
| `matched_preference_analysis.py` | Sec. VI-C, Table 16, Fig. 6 | The matched-configuration warning study: clarity and safety differences (scene-level Wilcoxon test, scene bootstrap CI), Fleiss κ, votes and ratio, scenes won (exact binomial test), the per-scene change from the original study, and the result by sampling stratum. The analysis was fixed before the ratings were seen. |
| `risk_error_propagation.py` | Sec. VI-E, Table 17 | How severity-class errors move a pothole between risk categories, including substitution of the human panel's class |
| `urgency_transition_labels.py` | Secs. V-A, V-B | The pipeline labels of the scenes whose urgency changes between the two methods |
| `config_effect_image_only.py` | Sec. VI-C | The image-only urgency distribution, published run against the matched configuration (300 ablation scenes) |
| `figures_5_6.py` | Figs. 5, 6 | Both figures, written to `results/figures/` |

## Need the ENPAD imagery or the Gemini API

| Script | Paper | Inputs |
|---|---|---|
| `generate_matched_warnings.py` | Sec. VI-C | Regenerates both warnings for the 50 study scenes in one run and one configuration. Needs the ENPAD scenes (`POTHOLE_ROOT`) and a Gemini API key. Output: `results/matched_warnings.json` (all 100 outputs, as rated). |
| `example_figures.py` | Sec. V-D, Fig. 8 | Draws a scene at random from the high→medium transition and prints both warnings verbatim. Needs the raw ENPAD frames (`POTHOLE_ROOT`). |
| `fig7_rated_example.py` | Sec. V-D, Fig. 7 | Selects the matched-study scene that all three raters preferred for the hybrid warning with the largest rating margin, and prints both rated warnings verbatim. Needs the raw ENPAD frames (`POTHOLE_ROOT`). |

Ratings: `data/human_studies/warning_study_matched_ratings.csv` (see `data/human_studies/README.md`).
