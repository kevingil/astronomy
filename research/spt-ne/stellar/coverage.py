from extract import *
def review():
    z=[]
    for j,row in enumerate(read('inputs.csv')):
        d=np.load(cache/f'abs84-{j}.npy')
        assert hashlib.sha256(d.tobytes()).hexdigest()==row['sha']
        z.append(np.isfinite(d).mean(axis=1))
    save('coverage.csv',[dict(**r,**{f'block{j}':a[i] for j,a in enumerate(z)}) for i,r in enumerate(read('positions.csv'))])
if __name__=='__main__':review()
