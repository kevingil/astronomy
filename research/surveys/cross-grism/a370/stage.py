from scan import *
def ready(name):
    import time
    for i in range(360):
        p=Path(name+'.csv')
        if p.is_file() and len(table(p))==16:return
        time.sleep(2)
    raise TimeoutError(name)
if __name__=='__main__':
    rows=[]
    for band,ha,lo,hi in windows:
        ready(band)
        for t in pick(band,'R'):rows.extend(collect(t,ha,lo,hi))
    out=distinct(rows)
    print('trials',len(out))
    if out:
        store('trials.csv',out)
        files=['protocol.md','prep.py','geometry.py','area.py','scan.py','stage.py','validate.py','../A370-models.csv','../A370-inputs.csv','F300M.csv','F335M.csv','trials.csv']
        with open('freeze.sha256','w') as f:
            for name in files:print(hashlib.sha256(Path(name).read_bytes()).hexdigest(),name,sep='  ',file=f)
