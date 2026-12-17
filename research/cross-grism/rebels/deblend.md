# Simultaneous line fits

This follow-up uses previously examined data. It tests how strongly the northern Hβ and 4960 measurements depend on blending with the south. It cannot replace the reserved test.

Use each component's joint 6036 position and redshift for all exposures. Fix the detector Gaussian widths at the joint 6036 values in each orientation, subtracting the approximate interpolation variance of 1/6 pixel squared. Normalize both templates to unit integral. For each detector and line, fit signed amplitudes simultaneously with a background plane over a box extending 8 pixels past the pair. Mask zeros, nonfinite samples and pixels flagged DO_NOT_USE, SATURATED or JUMP_DET. Reweight the fit using a Huber cutoff of 2.5 times the robust residual scatter.

Project comparison wavelengths 3.892–4.086 µm at 0.003 µm intervals, keeping at least 0.017 µm from each of the three northern predictions. Carry the same fractional wavelength shift into the southern template. Compute the median over exposures for both peaks separately and compare with the distribution of the corresponding control medians. Report both halves and the full set per orientation and program. Also check a background with a separate constant for every cross-dispersion row and a shared slope along dispersion. Report uncalibrated line strengths. Relative detector response and morphology may vary with wavelength. Overlapping controls and bright lines in the field limit interpretation of ranks and scatter.

## Results

The [signed fits](deblend-raw.csv) contain 24 exposures, 33 wavelengths and two background models. Here are the [pooled contrasts](deblend.csv) of the northern peak. Each entry gives the plane result followed by the row result. The contrasts use the median and scaled median absolute deviation of 30 comparison wavelengths.

| Program and dispersion | 5008 | 4960 | Hβ |
|---|---:|---:|---:|
| 6036 R | 15.91 / 17.92 | 4.39 / 5.22 | 1.57 / 0.77 |
| 6036 C | 19.09 / 14.92 | 5.27 / 3.16 | 1.54 / 1.24 |
| 6480 R | 10.07 / 8.45 | 2.33 / 3.18 | 2.42 / 1.77 |

For 4960 both program 6036 directions exceed all their shifted controls. One shifted control is at least as strong in 6480 for each background model. The 4960 to 5008 ratios in the plane fits are 0.28, 0.28 and 0.23. The data favor the oxygen interpretation, with weaker support in the second program. Hβ remains weak in all three groups.

Some comparison wavelengths retain as little as 9% of a profile after masking. A [sensitivity check](retained.csv) repeats the analysis with at least 70% or 80% of both templates retained, using controls with at least four surviving exposures. At 80% the plane contrasts for 4960 are 3.16, 4.09 and 2.05. Those for Hβ are 1.13, 1.05 and 1.95. There is no secure third northern transition. The line templates assume that Hβ follows the oxygen morphology, which may fail in real galaxies.
