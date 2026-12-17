"""Test G395H [O III]/Halpha trial across independent dither positions."""

from archive import (
    WCS,
    ThreadPoolExecutor,
    base,
    fits,
    get,
    hashlib,
    io,
    np,
    read,
    save,
    url,
)

trial = next(t for t in read("pairs.csv") if t["sign"] == "1")


def one(pair):
    j, i = pair
    name = f"jw05645097001_02101_0000{j}_nrs{i}_s3d.fits"
    f = io.BytesIO(get(name, 0, 57600))
    p = fits.Header.fromfile(f)
    h = fits.Header.fromfile(f)
    w = WCS(h)
    wave = w.spectral.pixel_to_world_values(np.arange(h["NAXIS3"])) * 1e10
    x, y = w.celestial.all_world2pix([[float(trial["ra"]), float(trial["dec"])]], 0)[0]
    print(name, x, y, wave[[0, -1]], flush=True)
    low, high = [(35515, 36870), (47980, 48310)][i - 1]
    rng = np.where((wave >= low) & (wave < high))[0]
    stride = h["NAXIS1"] * h["NAXIS2"] * 4
    start = f.tell() + stride * rng[0]
    data = get(name, start, len(rng) * stride)
    a = (
        np.frombuffer(data, dtype=">f4")
        .reshape(-1, h["NAXIS2"], h["NAXIS1"])
        .astype("f")
    )
    x0 = max(0, round(x) - 6)
    y0 = max(0, round(y) - 6)
    bg = np.nanmedian(a, axis=(1, 2))
    z = a[:, y0 : round(y) + 7, x0 : round(x) + 7]
    print(name, z.shape, np.isfinite(z).mean(), flush=True)
    np.savez_compressed(
        base / f"d{j}-{i}.npz", a=z.astype("f2"), bg=bg, x=x - x0, y=y - y0, v=wave[rng]
    )
    return {
        "dither": j,
        "det": i,
        "file": name,
        "url": url + name,
        "start": start,
        "n": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
        "date": p["DATE-OBS"],
        "time": p["TIME-OBS"],
    }


if __name__ == "__main__":
    with ThreadPoolExecutor(2) as pool:
        out = []
        for d in pool.map(one, [(j, i) for j in [1, 2, 3, 4] for i in [1, 2]]):
            out.append(d)
            save("parts", out)
