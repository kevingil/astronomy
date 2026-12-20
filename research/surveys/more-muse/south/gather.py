from prepare import *
import cubes,webb
folder=dest
cubes.folder=webb.folder=dest
early=[0,1,2,3]
late=[4,5]
def imaging():
    jobs=[r for r in read('images.csv') if r['instrument_name']=='NIRCAM/IMAGE']
    with ThreadPoolExecutor(2) as pool:out=list(pool.map(webb.download,jobs))
    save('webb.csv',[r for r,_ in out])
    cat=[t for _,ts in out for t in ts]
    if cat:save('webb-cat.csv',cat)
def spectra():
    with ThreadPoolExecutor(3) as pool:
        for stage,group in [('discover',early),('validate',late)]:
            save(stage+'.csv',list(pool.map(cubes.piece,[(j,k) for k in [7050,6300,4800,5550,7800,8550] for j in group])))
if __name__=='__main__':
    with ThreadPoolExecutor(2) as pool:
        a=pool.submit(imaging)
        spectra()
        a.result()
