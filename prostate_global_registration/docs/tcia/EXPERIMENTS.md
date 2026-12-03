# Validation parameter selection

The current defaults were selected on 83 validation patients / 124 MR-to-US pairs
from 480 completed configurations, with smoothing0 and a 128-cubed grid at 0.8mm.
Selection minimised patient-equal Target TRE over all completed pairs, without
excluding pairs by rotation angle. The selected configuration is PCA gain0.1,
mesh reduction0.1, 10000 ICP samples and at most150 ICP iterations.

See [the aggregate selection record](VALIDATION_SELECTION.json) for exact values.
Validation patient-equal TRE is7.120mm; target-equal TRE is6.828mm; Dice is0.829;
ASD is2.256mm; HD95 is5.884mm. There are123 pairs with matched Targets and164
matching Targets. The cohort contains83 patients; patients without matching
Targets do not contribute Target TRE. Target labels are evaluation-only during
an individual fit; validation Target TRE was used for cohort-level selection.

Patient-equal TRE averages Targets within a pair, pairs within each patient,
then patients. Target-equal TRE pools individual matching Target distances.
Gland surface metrics and Dice are averaged over pairs. All124 registrations
completed,34 meet the30-degree review threshold, and4 have an MR bounding-box
outside flag. The angle threshold is not an exclusion rule in these metrics.
Review export geometry and clipping flags before downstream use.

The validation cohort is part of a patient-disjoint train/validation/test split.
Preserve the original manifest. The supplied split-ratio description differs
from historical counts, so no exact ratio is claimed here. No new held-out test
result is reported for this selected profile; earlier metrics from a different
profile/grid must not be presented as its test performance.
