import json, time
from xrayhunt.strategies import fermi_unassoc as F
t0=time.time()
tg=F.select(limit=10, class_filter="source_type IN ('MSP','msp','PSR','psr')")
print(len(tg), "targets", round(time.time()-t0,1)); print(tg["name","class_1","assoc_name_1","semi_major_axis_95","signif_avg"])
x,stats=F.xsearch(tg); print("xsearch", round(time.time()-t0,1))
v=F.vet(x) if len(x) else []; r=F.rank(v)
out={"targets":[{"name":str(t["name"]),"class":str(t["class_1"]),"assoc":str(t["assoc_name_1"])} for t in tg],"stats":stats,"ranked":r}
json.dump(out,open("xrayhunt_runs/blind_psr/blind.json","w"),indent=1,default=str)
for t in tg:
    n=str(t["name"]); rows=[q for q in r if q["fermi"]==n]
    st=[s for s in stats if s["fermi"]==n]
    print(n, str(t["assoc_name_1"]), "| n_in by cat:", {s["catalog"]:s["n_in"] for s in st},
          "| psrcat hit:", any(q["known"]["psrcat"]["n"]>0 for q in rows),
          "| simbad Psr:", any(any(row.get("otype","").strip() in ("Psr","MSP") for row in q["known"]["simbad"]["rows"]) for q in rows),
          "| errors:", sorted({e for q in rows for e in q["lookup_errors"]}|{s["catalog"] for s in st if s["status"]!="ok"}))
print("total", round(time.time()-t0,1))
