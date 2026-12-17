# Does Legacy Surveys DR11 already include SPT northeast 84?

**[Updated identification check](../perimeter/priority/field/epochs/)** · Euclid Q1 contains separate detections of 242, 84 and 89. Earlier reports describe the search before the frame catalogs were inspected. Prior spectroscopy remains a separate question.

**A previous blended detection remains plausible.** The 0.364″ offset between the Euclid peak and DR11 0626m482-10305 is larger than a typical field offset. It is common among faint or noisy sources near brighter neighbors. The data favor a single optical peak. Neither a distinct second source nor the absence of an earlier detection is established.

![Euclid VIS residuals](second.png)

The green circle is 84. The cross is the Legacy position. On Euclid deep VIS, fitting a point source at the cross together with a freely centered elliptical Gaussian at the circle gave **−2.38 to −0.009 nJy** for the point source in [18 fits](second.csv). These used three empirical point profiles, three fitting radii and two local background orders. Negative estimates indicate no positive signal. These are neither physical fluxes nor upper limits. The fit does not exclude variability between surveys.

## Field comparison

The [comparison](registration.csv) matches primary DR11 detections to local Euclid VIS peaks with smoothed intensity above five robust field noise scales and a maximum distance of 0.8″. The peak grid has 0.1″ pixels. A hundred sources with r signal-to-noise above 10 and fracflux below 0.5 have median separation 0.061″. Only three exceed 0.35″. In contrast, 12 of 39 matches with r signal-to-noise below 10 and fracflux at least 0.5 have separation above 0.35″. This second group includes 84 itself. Some matches could be chance superpositions. These descriptive counts are conditioned on finding a peak and cannot give a probability of identity.

## Refit of DR11 stacks

![DR11 observations and residuals](scene.png)

The [input manifest](data.csv) covers the image, model and inverse-variance maps for each band. In columns three and four the color scale spans ±2.7 nominal pixel errors. Column four adds back our estimate of the catalog component to the published residual. Column five shows a fit at the Euclid position. The example uses a Moffat profile from model source 9892, a plane and a 1.4″ exclusion around the bright neighbor.

The [fits](scene.csv) compare the DR11 position with the Euclid position using three empirical width estimates from modeled point sources 9892, 10665 and 10447. A very bright initial reference 9730 was unsuitable because the i-band model core alone gave a grossly inconsistent flux. Use three exclusions around the bright neighbor and either a constant or a plane. At the VIS position add 0.107″ Gaussian dispersion in quadrature by smoothing the template. This approximates the intrinsic extension. Allowing signed fluxes exposes degeneracies.

All 18 r-band variants prefer the Legacy position over shifting the model to the Euclid position. Their weighted squared residual differences range from 7.5 to 33.1. All 18 joint fits give a negative contribution at the Euclid position. Structured residuals of the bright neighbor are visible. PSF estimates from catalog models are approximate, model subtraction depends on the original catalog position and stack pixels are correlated. The fits do not constitute formal odds or independent confirmation of the DR11 object. A decisive reassessment needs individual exposures with a joint bright-neighbor model.

Run obtain.py, scene.py, compare.py and second.py here using the project environment and cached [northeast data](../). Run check.py offline to verify the tables.
