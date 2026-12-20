from slits import cache, hashlib, base, ThreadPoolExecutor, csv, requests, fits, bz2, io


def raw(name):
    path = cache / ("raw_" + name + ".bz2")
    url = base + "file/" + name
    if not path.exists():
        r = requests.get(url, timeout=100)
        r.raise_for_status()
        path.write_bytes(r.content)
    data = path.read_bytes()
    with fits.open(
        io.BytesIO(bz2.decompress(data) if data[:2] == b"BZ" else data)
    ) as hd:
        print(
            name,
            len(hd),
            [
                (e.data.shape, e.header.get("DETSEC"), e.header.get("DATASEC"))
                for e in hd[1:]
            ][:4],
            flush=True,
        )
        return [name, url, hashlib.sha256(data).hexdigest(), hd[0].header["CENTWAVE"]]


if __name__ == "__main__":
    with ThreadPoolExecutor(2) as pool, open("spectrograph.csv", "w") as out:
        w = csv.writer(out, lineterminator="\n")
        w.writerow(["name", "url", "sha", "center"])
        w.writerows(
            pool.map(raw, [r["file"] for r in csv.DictReader(open("gmos.csv"))])
        )
