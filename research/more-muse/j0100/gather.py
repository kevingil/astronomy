from prepare import *
import cubes,webb
folder=dest
cubes.folder=webb.folder=dest
early=[0,1,2]
late=[3,4,5,6]
def imaging():
    jobs=[r for r in read('images.csv') if r['instrument_name']=='NIRCAM/IMAGE']
    with ThreadPoolExecutor(2) as pool:out=list(pool.map(webb.download,jobs))
    save('webb.csv',[r for r,_ in out])
    cat=[t for _,ts in out for t in ts]
    if cat:save('catalog.csv',cat)
sys.path.append('../south')
if __name__=='__main__':
    import webb_image
    imaging()
    with ThreadPoolExecutor(2) as pool:
        save('webb-images.csv',list(pool.map(webb_image.getimage,read('images.csv'))))
