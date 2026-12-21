# Catalog, SIMBAD & Gaia DR4 Closure Log — CD-40 5673 (`Hen 3-349` / `TIC 45918514`)

Checked on `2026-12-21 UTC` around `RA = 149.86167°, Dec = -41.15370°`. Full machine-readable ledger: [catalog_checks.csv](skydex/findings/code/tic-45918514/catalog_checks.csv).

## Prior Identifications (Explicitly Credited)
- **SIMBAD (via CDS Sesame):** Main ID **`CD-40 5673`** (`otype = Em*`; aliases **`Hen 3-349`**, **`WRAY 15-480`**, `GSC 07698-01777`, `TYC 7698-1777-1`, `TIC 45918514`; only 2 historical references: Wray 1966 PhD thesis + Henize 1976; `0` OpenAlex/arXiv works across all aliases).
- **Gaia DR4 (`2026-12-03` release, reassigned `source_id = 5418810982964885632` from DR3 `5418810982955369856`):**
  - `gaiadr4.gaia_source` & `vari_classifier_result`: `phot_variable_flag = VARIABLE`, `phot_variable_score = 0.99998`, conflicting automated classes (`Multiclass prob_ell = 0.535` vs `Ovr prob_be_gcas = 0.844`, `Ovr prob_ell = 0.0085`).
  - `gaiadr4.vari_classifier_feature`: `ls_frequency = 0.06428388 d⁻¹` (`P/2 = 15.5560 d`, `LS_G = 0.9196`, `log10(FAP) = −58.5`).
  - `gaiadr4.ap_xp` & `all_source_rvs`: `spectraltype_espels = B`, `ew_espels_halpha = −0.285 ± 0.025 nm` (`prob = 0.941`), `teff_gspphot = 16,465 K`, `logg = 3.683`, `A₀ = 1.889 mag`, `d = 1,853 pc`, `fraction_emission_lines = 0.578` (`rv_nb_transits = 0`, invalidating RVS RVs).
  - **Zero orbital solutions in Gaia DR4:** `0` rows in `nss_two_body_orbit`, `nss_acceleration_astro`, `nss_non_linear_spectro`, `nss_two_body_orbit_supp`, `rvs_two_body_orbit`, `rv_combined_orbital_solutions`, `vari_compact_companion`, `vari_eclipsing_binary`, `bh_two_body_orbit`.

## Clean Empty Variability / Binary / Exoplanet Checks (28 / 28 = 0 matches)
- VSX, GCVS, NSV, ASAS-SN V, ASAS-SN g (Christy+2023), ASAS-SN Bright, ASAS-3 ACVS, Gaia DR3 (`I/358`, A&A 674, `I/357` NSS), Kostov+2025, IJspeert+2024, Prša+2022, Fetherolf+2023, Green+2023, WISE Var, KELT, CRTS SSS, Symbiotic catalogs (Merc+19, Akras+19), TNS, ExoFOP-TESS, OpenAlex (all aliases), and `macrogrants/skydex`.
