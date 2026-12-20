from fetch import jobs, read

jobs("imprints.csv", [(r["name"], r["url"]) for r in read("calibration.csv")])
