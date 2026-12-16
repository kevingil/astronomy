# SPT J0411 inner pair

[← Findings](../) · [SkyDex draft](skydex/findings/muse-spt0411-inner.md) · [Reproduction files](skydex/findings/code/muse-spt0411-inner/) · [Prior work](../../research/ab/catalog/) · [Lens test](../../research/ab/model/)

**Paired gas redshift at z ≈ 0.9219.** A patch of oxygen emission in the glare of the central galaxy shares a redshift with gas near a previously flagged spiral 6.53″ away. The gas emitted the light about 7.61 billion years ago in Planck18 cosmology. The bright foreground cluster and the published outer arc are at different redshifts.

| MUSE field | Two fixed apertures |
|---|---|
| ![Cyan oxygen over amber continuum with A southeast and B northwest](skydex/findings/assets/muse-spt0411-inner/field.webp) | ![Resolved oxygen doublet and Hβ in both regions](skydex/findings/assets/muse-spt0411-inner/spectra.webp) |

Four October 2025 nights give consistent [O II] doublets. Their fitted spacings agree with atomic wavelengths even when allowed to vary. An additional extraction near the detector edge shows Hβ in both places. The [fits](skydex/findings/code/muse-spt0411-inner/results.csv) give z = 0.921886 and 0.921936, a difference of about 8 km/s. The precision of those digits exceeds the absolute calibration.

## What could be new

[Euclid Q1, Figure 8b](https://arxiv.org/pdf/2503.15330v1#page=10) flagged the northwest spiral as lensed. [Euclid DR1](https://arxiv.org/pdf/2611.15891#page=4) measured the outer arc at z = 1.771. The possible contribution here is the redshift measurement and a proposed link to the southeast feature. We found no earlier explicit pairing in the sources checked. Priority remains open.

The [geometry test](../../research/ab/model/) is mixed. One circular isothermal lens cannot explain the two scales. A shallower model fitted to the radii recovers bright emission at only 22 of 40 predicted sample locations, and the line widths differ. One continuous structure or related galaxies could share these velocities. A second lensed source plane needs independent modeling and resolved counterimage tests.

## Do we see one galaxy twice?

[Separate reconstructions and spectral tests](../../research/ab/inversion/) leave the identity open. A could show part of the region visible in B. Whether B’s brightest point should repeat depends on the mass assigned to the foreground galaxies. Two gas velocity fields also predict the later spectra about as well. The maps show where ionized oxygen could lie under one mass model. The stellar structure remains unknown.

![Observed oxygen emission and conditional reconstructions from opposite sides](../../research/ab/inversion/extended.png)

[Compare the gas velocities](../../research/ab/inversion/velocity.png) · [See the effect of heavier foreground galaxies](../../research/ab/inversion/strongmass.png)

## Submission decision

**Ready for SkyDex review as a paired spectroscopic measurement and candidate association.** The [outer arc and stellar tests](../../research/ab/decision/) leave the counterimage interpretation unresolved. A lens constrained by the magnesium absorption in the larger arc predicts the later oxygen spectra about as well as two separate gas flows. The two peaks could also lie within one extended system.

![Cluster continuum, distant arc in magnesium absorption and inner gas in oxygen emission](../../research/ab/decision/arc.png)

[Read the draft](skydex/findings/muse-spt0411-inner.md) · [Review the checker results](../../research/ab/decision/checker.md) · No public SkyDex submission yet.
