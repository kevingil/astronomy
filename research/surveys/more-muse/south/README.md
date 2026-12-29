# SPT J0421−4845, southern pointing

[Protocol](protocol.md) · [Trial list](trials.csv) · [Later tests](tests.csv) · [Native fits](refined.csv) · [Wider maps](wings.csv)

Eight of nine positive tests and seven of ten negative tests repeated. **No separate uncataloged host is confirmed.** The bright emission near z ≈ 0.7616 produces multiple triggers. A high repeat score can measure real light from a neighboring source.

![Wider maps of the five close tests](wings.png)

The circles mark the five positive trials close in redshift. West is right, north up. The right panels show [O III] 5007 over ±3.25 Å around the trial 0 prediction, with sidebands 9–23 Å away. The groups use independently registered blocks. Images are scaled separately. Trial 0 has a bright stellar counterpart. Trial 6 has its own peak near a cataloged source about 4″ north.

| Trial | Wider check |
|---|---|
| 3 | The local centroid fit hits its southern limit. The brightest oxygen emission within 1.7″ is 1.18–1.26″ from the trial. A faint cataloged elongated feature nearby could contribute light. |
| 4 | The trial is 1.295″ from the nearest catalog position. Its oxygen fit hits its eastern limit. The brightest emission is 1.43–1.45″ away near trial 0. There is no convincing independent stellar peak. |
| 8 | The fitted center hits the western limit. The brightest emission is 1.09–1.10″ away. In a 0.2″ aperture the native map has no positive excess at the trial position. |

![Direct images around all eight repeats](repeat.png)

Here 4″ squares combine HST F814W and Webb F150W2, with orange trial circles and cyan F150W2 catalog markers. The other three repeats, 9, 11 and 17, have trial centers within 0.16″ of catalog entries. Their median gas redshifts in native fits are approximately 0.5327, 0.7875 and 0.5968. Trial 14 failed the second and third predictions. Its apparent Hα nearly coincides with the [O III] 4959 line near z ≈ 0.7616.

The [literature search](papers.csv) and [position queries](prior.csv) are preliminary. A positional match or proximity to a lens does not establish lensing. The native centroid fits were allowed at most 0.65″ per axis and use spectra at the original positions. The wider maps are exploratory follow-up.

## Replay

The [six MUSE blocks](muse.csv) contain 12 distinct exposures. Four blocks on the first two dates supplied [discovery](discover.csv) and the remaining two dates supplied [validation](validate.csv). The [early](early-offsets.csv) and [late](late-offsets.csv) continuum shifts in native 0.2″ pixels were found by correlation with HST F814W. The largest adjustment was 2.11″. The [Hubble](hubble.csv) and [Webb](webb-images.csv) images are from programs 14252 and 5594. [Positions](catalog.csv) include both observatories and repeat entries from multiple filters. The bright central system is evident in the [high-pass image](field.png).

Use the [GS347 environment](../../../gs347/). Keep the [manifest](freeze.sha256) separately if generating a new discovery sample. Run from this folder with the parent ESO and footprint caches available. For a fresh run insert `python screen.py early` before the checksum verification. The historical run used the same stage launcher as [FCC 224](../leda/automate.py).

```sh
python check.py
python prepare.py
python gather.py
python hubble.py
python webb_image.py
python align.py
sha256sum -c freeze.sha256
python screen.py late
python refine.py
python display.py
python wings.py
python literature.py
```
