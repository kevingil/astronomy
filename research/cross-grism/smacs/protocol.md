# Paired NIRCam dispersion search, SMACS module A

Use program 4043 F444W, the 02101 row and 09101 column groups for
selection and 04101 and 11101 for replication. Each group contains
four dithers. The two directions span two UTC dates in one visit.
Inputs are separate integrations with matched dithers. Do not treat
the geometry, detector artifacts, or astrophysical contaminants as
independent. Work without preselecting direct-image sources.

Continuum-subtract each dispersed trace and suppress detector stripes.
Use signed matched filtering and robust local noise. Retain peaks
in both signs. Look for the [O III] 5008 line in both orientations
with signed scores ≥4 in each discovery stack. Solve the two projected
positions for sky location and wavelength between 3.91 and 4.96 µm.
Require agreement of the stronger line within 2.5 pixels per axis
and a signed 4960 score ≥1 in both directions, ≥2.5 in at least one.
Merge duplicate solutions. Freeze the full table and code before
sampling replication. Require the stronger line to reach 3 in each
later group, the weaker line 1 in both and 2 in one. Report Hβ for
all candidates. Additional lines, independent morphology, direct
source checks and literature checks would be required for a discovery.
Treat missed centroids and post-selection adjustments as exploratory.

### Detector check before validation

The pilot discovery stacks had 17,503 and 19,210 negative peaks.
Two raw strips showed about 96% of pixels scoring below −5
within two pixels per axis of missing or zero-valued data. The
pilot failed while writing the combined table with inconsistent
columns. No replication scores were inspected. Preserve its input
hashes, peak densities, code and pixel checks. Repeat using
Gaussian weights normalized by valid coverage, exclude missing
values, zeros and extreme negative pixels (≤−0.25), and mask
weights below 0.82. Keep the same selection and replication cuts.
