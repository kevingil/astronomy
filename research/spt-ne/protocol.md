# Northeast SPT outer field

This expands the earlier [17″ search](../surveys/ab/muse/protocol.md). The original
20.52″ cutouts and their continuum registration were previously examined.
For conservative separation, require radius >22″ for fresh claims, with a
further pixel overlap check on finalists. Inner detections are controls or
exploratory. Use 4468235 and 4468238 for discovery. Stage 4468241 and
4468244 without examining their signals until the candidate table, selection
and validation code are frozen. They share one night. Never treat different
wavelength tiles, reductions or members of the same line as independent visits.

Search air wavelengths 4800–9298.75 Å on a 0.4″ grid centered at
62.814926°, −48.315190°. Use the existing per-block Euclid offsets.
Smooth with a 0.34″ spatial and 1.4375 Å spectral Gaussian, subtract
local sidebands centered ±17.5 Å, exclude 5778–5990 Å and high-noise
channels, and standardize by robust field scatter. Missing channels contribute
zero evidence. The discovery statistic sums the three strongest signed line
scores capped at 9 each. Require at least 4.5, 3.2 and 2.2 respectively and
sum ≥13, identically for both signs. See search.py for grid and merging.
These are screening scores, not Gaussian significance claims.

Freeze the three highest scoring transitions per position in both signs.
At precisely those channels and coordinates in the validation stack require
each ≥2, the strongest ≥4, and positive signed response in each block in
the strongest two discovery transitions. Calculate a one-sided Gaussian
reference tail for the signed sum of the three validation scores divided
by √3 and multiply by the total number of frozen positive and negative
hypotheses. Require adjusted reference tail <0.001. This approximation does
not cover structured residuals. Also inspect field controls at fixed
wavelengths, negative matches, neighbors, spectral profiles, line ratios,
individual visits, channel maps, registration and instrumental flags before
any physical claim. Include all searches in any final false-alarm assessment.

Use a nearest catalog separation >0.8″ to prioritize inspection. This is
neither a novelty criterion nor a claim about association. Require a distinct,
resolved continuum component at the line position, free from plausible
foreground, shared-host, multiple-image or blending explanations, and a
fresh prior-work audit. Report failures explicitly.
