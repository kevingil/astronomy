---
name: xray-vet
description: Skeptic checklist for one X-ray candidate from an xrayhunt run; tries to prove it is known, artefactual or chance before it can be written up for skydex.
---

# Vet one X-ray candidate

Input: one row of `candidates.json` (name, ra, dec, poserr, parent Fermi source).
Output: a verdict `survives | known | artefact | chance | undecided` with the evidence.

1. **Known?** `xrayhunt known RA DEC --err E`. Then widen: SIMBAD 30", ATNF 2',
   and every X-ray catalog in the registry (`xrayhunt cone <cat> RA DEC`).
   Search ADS/arXiv for the 4FGL name and the X-ray name (TRAPUM, GBNCC,
   FAST, MeerKAT and Parkes searches publish new MSPs in unassociated fields
   constantly). Record sources and date.
2. **Same source in more than one X-ray catalog?** Consistent position and
   flux across 4XMM / CSC / 2SXPS / eRASS1 argues it is real.
3. **Artefact?** 4XMM: check `sum_flag` / `confused`; detections at the
   edge of the field or on a bright source's PSF wing are suspect. Use the
   catalog quality flags, not the summed significance.
4. **Chance?** Compare with the field's annulus expectation. One source in an
   ellipse that expects 3 by chance is not evidence.
5. **Physical sanity.** X-ray/gamma flux ratio for MSPs is roughly 1e-4 to
   1e-2; blazars sit higher and are radio-loud. A Gaia counterpart with
   significant parallax and G < 15 is probably a coronal star, not a spider.
6. **Next observation** that would confirm it (radio pulsation search, optical
   light-curve period, X-ray timing) goes in "Open questions".

Never treat two agents agreeing as independent confirmation.
