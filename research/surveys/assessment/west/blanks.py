from spectra import cache, fits, load, measure, np, read, save

out = []
for f in ["sky.fits"] + [r["name"] for r in read("imprints.csv")]:
    data = load(cache / f)
    h = fits.getheader(cache / f, 1)
    yy, xx = np.indices(data[1].shape[1:])
    xy = ((xx + 1 - h["CRPIX1"]) * 0.1, (yy + 1 - h["CRPIX2"]) * 0.1)
    for line in ["O3", "O3w", "Hb", "Ha"]:
        for dx in [1.705, 1.305, 0.0]:
            m = measure(data, xy, line, 0.2, dx=dx)
            if m:
                out.append(dict(file=f, **m[0]))
save("blanks.csv", out)
