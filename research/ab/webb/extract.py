"""Fetch and inventory individual NIRSpec x1d products for MSA science shutters."""

from common import *


def fetch(f):
    field, row = f
    name = row["productID"].replace("-PRODUCT", "_x1d.fits")
    url = "https://mast.stsci.edu/api/v0.1/Download/file?uri=mast:JWST/product/" + name
    result = dict(
        field=field,
        product=name,
        url=url,
        sha256="",
        sourceid="",
        ra="",
        dec="",
        n_valid="",
        wmin_um="",
        wmax_um="",
        status="",
    )
    try:
        p = cache / name
        result["sha256"] = download(url, p)
        with fits.open(p) as h:
            t = h["EXTRACT1D"].data
            hh = h["EXTRACT1D"].header
            good = (
                (t["DQ"] == 0)
                & np.isfinite(t["FLUX"] + t["FLUX_ERROR"] + t["WAVELENGTH"])
                & (t["FLUX_ERROR"] > 0)
            )
            w = t["WAVELENGTH"][good]
            result.update(
                sourceid=hh.get("SOURCEID"),
                ra=hh.get("SRCRA"),
                dec=hh.get("SRCDEC"),
                n_valid=len(w),
                wmin_um=min(w, default=""),
                wmax_um=max(w, default=""),
                status="ok",
            )
    except Exception as e:
        result["status"] = str(e)[:90]
    return result


if __name__ == "__main__":
    with ThreadPoolExecutor(4) as pool:
        rows = []
        for r in pool.map(
            fetch,
            [
                (field, t)
                for field in fields
                for t in read("coverage-" + field)
                if t["instrument_name"] == "NIRSPEC/MSA" and "_s" in t["productID"]
            ],
        ):
            rows.append(r)
            if len(rows) % 8 == 1:
                print(r, flush=True)
        save("x1d", rows)
