from fetch import cache, jobs, json


def files():
    for i in [230225216, 230488363]:
        for row in json.loads((cache / f"products{i}.json").read_text())["data"]:
            name = row["productFilename"]
            if name.endswith("_s3d.fits") and "nrs" in name:
                yield (
                    name,
                    "https://mast.stsci.edu/api/v0.1/Download/file?uri="
                    + row["dataURI"],
                )


if __name__ == "__main__":
    jobs("exposures.csv", sorted(files(), key=lambda x: "nrs2" in x[0]), 3)
