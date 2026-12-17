# SPT J0411 central pointing, outer field

[Protocol](protocol.md) · [Discovery](discoveries.csv) · [Independent nights](validation.csv) · [Legacy DR11 comparison](validation-legacy.csv)

**No isolated outer candidate passed the replication screen.** Of 52 signed hypotheses, 10 positive and 11 negative hypotheses repeated. Outside 22″ there were six positives and seven negatives. Two positives and three negatives repeated there. The two positive repeats, trials 41 and 48, land on the same bright cataloged system, Euclid deep −627927893483332236 and Legacy DR11 0626m482-9779. The proposed redshifts disagree. Neither is adopted. Repeated signed residuals around bright sources limit this screening method.

| Trial | Test on the two later nights |
|---|---|
| 23 | The predicted Hα and [N II] scores fell to 1.04 and −0.39. |
| 30 | All three scores fell below 1.5. |
| 37 | Two strong lines, but [O III] scored 1.96, below the frozen 2.0 cut. A Euclid center lies within 0.48″. |
| 49 | An alternate interpretation of 23 also failed. |

![Euclid images and three MUSE tests for the isolated positions](validation.png)

Green circles mark the trial positions. Cyan crosses show earlier catalog centers. West is right, north is up and axes are in arcseconds. MUSE panels sum standardized scores from all four blocks for illustration. Only the last two blocks supplied the validation scores above.

During a network interruption we also [screened the first 15 spectral sections](partial.csv) of the discovery observations. Those are exploratory results with separate row numbers. The final [locked list](freeze.sha256) used all 20 sections per discovery block before the later blocks were searched. The earlier central study had already examined the central area. No independent new-object claims are made there. The [wider-field registration](offsets.csv) differs from the original correction by less than 0.023″ in each block.

Run from this folder on a scratch checkout with the [northeast dependencies](../spt-ne/README.md). Preserve the historical manifests when comparing new downloads. The input lists identify [discovery](discover.csv), [replication](validate.csv) and [images](imaging.csv). For the DR11 cross-check, use the same direct brick downloaded by the northeast follow-up.

```sh
python run.py download
python run.py search
sha256sum -c freeze.sha256
python audit.py
python inspect_field.py discoveries
python inspect_field.py validation 23 30 49
python partial.py
python inspect_field.py partial 12 18 21 23
```

## Ultraviolet follow-up

The [two-pointing search](../spt-ne/uv/) found one positive repeat. The northeast neon doublet supports the existing z ≈ 0.431 complex.
