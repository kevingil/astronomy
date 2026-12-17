"""Raw nearest-spaxel subcubes centered on the fixed test positions."""
from grid import np,load,base,cache,bands,read,sys
from scipy.ndimage import map_coordinates

def collect(ids):
    trials=read(base/'discoveries.csv')
    for j in range(4):
        parts={k:[] for k in ids}
        waves=[]
        for b in bands:
            v,a,xy=load(j,b)
            cut=slice(20,200)
            waves.append(v[cut])
            for k in ids:
                r=trials[k]
                px,py=xy+2*np.array([int(r['j'])-70,int(r['i'])-70])
                X,Y=round(px),round(py)
                parts[k].append((a[cut,Y-23:Y+24,X-23:X+24].copy(),px-X,py-Y))
        for k in ids:
            p=parts[k]
            assert np.ptp([q[1] for q in p])<.001 and np.ptp([q[2] for q in p])<.001
            np.savez(cache/f'spec-{k}-{j}.npz',flux=np.concatenate([q[0] for q in p]),v=np.concatenate(waves),
                     x=(np.arange(47)-23-p[0][1])*.2,y=(np.arange(47)-23-p[0][2])*.2)
        print(j,flush=True)

if __name__=='__main__':
    collect([int(k) for k in sys.argv[1:]])
