# ACT J0414 follow-up

[New wider search](wide/) · [One-page comparison](wide/wide.pdf) · A second possible emission peak near trial 200 and repeatable optical elongation at trial 192.

[Earlier catalog review](../surveys/ab/catalog/ACT.md) · [DR11 matches](matches.csv) · [Image fits](widths.csv) · [Emission tests](red-test.csv) · [Absorption tests](absorption.csv)

**192 has an extended optical peak and a plausible doublet. Its redshift remains provisional.** At 63.553752°, −46.207327°, the nearest DR11 center is 2.285″ away. Fitting the native Euclid deep VIS image with a Gaussian plus a plane or quadratic surface gives apparent widths of 0.421–0.435″ by 0.255–0.275″ at half maximum. The fitted center is about 0.12″ from the MUSE position. Q1 fits are less stable. The foreground and lens geometry preclude inferring an intrinsic morphology from these widths.

At z = 1.146428, the predicted [O II] wavelengths of 7997.66 and 8003.63 Å have local scores 4.94 and 8.35 on the early night, 3.11 and 6.66 on the later night. These are contrasts relative to a local spectral median and median absolute deviation, without a trials correction. [Ne III], Hδ and Hγ do not replicate. The 9316.5 Å Hγ trial originally scored 6.79 and −1.88 with approximate cutout registration. Matching the actual small and original reference WCS shifted extraction by one pixel in each axis. The corrected scores are 2.10 and −1.65. The oxygen pair persists. The ten absorption predictions also fail to replicate. Fe II 2600 is near strong night-sky emission.

These are follow-up checks on the existing data. We used four products on two nights, omitting product 2 because the large alignment shift places the extraction outside the smaller cutout. Both [red](red-inputs.csv) and [blue](blue-inputs.csv) tables include raw filenames and science hashes. The [earlier ledger](../surveys/ab/muse/act-inputs.csv) links the original files. Further confirmation would require independent transitions such as Hβ and [O III] at about 1.044 and 1.075 μm.

**200 remains a gas detection.** The nearest DR11 center lies 3.345″ away. All 12 deep VIS Gaussian fits hit a parameter bound. No reliable standalone optical shape follows from those fits.

Run `python compare.py`, `python shapes.py`, `python red.py` and `python absorption.py` from this folder. The [Legacy brick](input.csv) and [Euclid range hashes](tiles.csv) identify the inputs. The scripts share the northeast search cache and Python dependencies.
