from retrieve import cache, csv, requests, ThreadPoolExecutor, hashlib


def get(job):
    name, u = job
    if (cache / name).exists():
        return [name, u, hashlib.sha256((cache / name).read_bytes()).hexdigest()]
    try:
        r = requests.get(u, timeout=35)
        r.raise_for_status()
        if name.endswith("xml") and b"<TR>" not in r.content:
            print(name, r.text[-180:])
            return
        print(name, len(r.content), r.text[:46], flush=True)
        (cache / name).write_bytes(r.content)
        return [name, u, hashlib.sha256(r.content).hexdigest()]
    except Exception as exc:
        print(name, str(exc)[:150], flush=True)


if __name__ == "__main__":
    jobs = [
        (f"{band}.xml", "https://svo2.cab.inta-csic.es/theory/fps/fps.php?ID=" + code)
        for band, code in [("VIS", "Euclid/VIS.vis")]
        + [(b, "Euclid/NISP." + b) for b in "YJH"]
        + [(b, "CTIO/DECam." + b) for b in "griz"]
    ]
    jobs += [
        (
            f"t{i}.dat",
            "https://raw.githubusercontent.com/gbrammer/eazy-photoz/master/templates/EAZY_v1.0/eazy_v1.0_sed"
            + str(i)
            + ".dat",
        )
        for i in range(1, 7)
    ]
    with ThreadPoolExecutor(4) as ex, open("templates.csv", "w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["name", "url", "sha"])
        w.writerows(filter(None, ex.map(get, jobs)))
