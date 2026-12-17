# Preflight for two lens fields

Run `python verify_fields.py` and `python lit.py` here. The central ESO samples record provenance and angular sampling. The MAST cone covers the quasar. The [initial text queries](queries.csv) are incomplete. The alias DESI-090.9854-35.9683 led to the Carousel Lens papers in the [DES follow-up](../des0603/). The [quasar follow-up](../erass/) uses MUSE narrow-field data.

## Widening coverage

[Euclid VIS coverage](coverage.csv) records 21 additional MUSE field centers from the multi-night ranking. The IRSA DR1 released VIS mosaic query returned no rows at those centers. The [Carousel control](vis-check.csv) returned the expected science mosaic. This is a test at the exact field centers only. Run `python surveyvis.py` for the additional fields.

[ESO 399-20](ESO399-20-blocks.csv) has overlapping HST F814W imaging and two MUSE spatial scales. The narrow-field observations have 22 separate exposures on five dates. The wide-field observations have ten more exposures on two dates. Two narrow-field products with observation ID 4131195 have distinct raw inputs on different nights. Use the product identifiers and the raw inputs when splitting these data. The 7400–7410 Å preflight is for coverage only. Call `run('ESO 399-20')` from `verify_fields.py` to refresh the metadata.
