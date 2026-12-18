from raw_slit import *
import numpy as np
from scipy.signal import find_peaks
from scipy.ndimage import median_filter


def load(r):
    b = (cache / ("raw_" + r["name"] + ".bz2")).read_bytes()
    assert hashlib.sha256(b).hexdigest() == r["sha"]
    with fits.open(io.BytesIO(bz2.decompress(b) if b[:2] == b"BZ" else b)) as h:
        arr = []
        for c in h[1:]:
            a = c.data.astype(float)
            if c.header["DATASEC"].startswith("[1:"):
                arr.append(a[:, :1024] - np.median(a[:, 1027:], 1)[:, None])
            else:
                arr.append(a[:, 32:] - np.median(a[:, :29], 1)[:, None])
        return np.hstack(arr)


# Approximate wavelength coverage at the detector rows of the pair. Not a calibrated spectrum.
from slits import get, json, base

if __name__ == "__main__":
    checks = []
    for r in csv.DictReader(open("gmos.csv")):
        meta = json.loads(get(r["metadata"].split(base)[1]))[0]
        rec = dict(
            file=r["file"],
            kind=meta["observation_type"],
            mask=r["mask"],
            center_nm=int(round(1000 * float(r["center"]))),
        )
        if rec["kind"] == "OBJECT":
            data = load(
                next(
                    t
                    for t in csv.DictReader(open("spectrograph.csv"))
                    if t["name"] == r["file"]
                )
            )
            # Average over central slit rows. Mask 15 design y ~1836, mask 16 uses approximate rows.
            spec = np.median(data[1840:1880], axis=0)
            f = spec - median_filter(spec, 41)

            def peak(i, j):
                return int(i + np.argmax(f[i:j]))

            green = peak(1200, 1490)
            red = peak(green - 784, green - 736)
            weak = peak(red - 77, red - 56)
            assert f[green] > 100 and f[red] > 20 and f[weak] > 6
            # Detector gap between red and green. Bracket with 0-40 binned pixels.
            limits = [
                6300.30 + red * (6300.30 - 5577.34) / (green - red + g) for g in [0, 40]
            ]
            pred = 6300.30 + (red - weak) * 0.95
            assert abs(pred - 6363.78) < 7
            rec.update(
                green=green,
                red=red,
                weak=weak,
                edge0=round(limits[0]),
                edge40=round(limits[1]),
            )
        checks.append(rec)
    with open("slit_range.csv", "w") as f:
        w = csv.DictWriter(f, checks[0], lineterminator="\n")
        w.writeheader()
        w.writerows(checks)
