from strips import *
def retry(t):
    u=next(u for i,j,u in urls('dr1') if j==t['j'])
    h,off,digest=gethead(u,int(t['quad']))
    a,b=WCS(h).celestial.all_world2pix(ra,dec,0)
    return dict(j=t['j'],url=u,quad=t['quad'],name=h['EXTNAME'],offset=off,u=float(a),v=float(b),sha=digest)
if __name__=='__main__':
    t=next(t for t in read('predictxy.csv') if t['j']=='00')
    url=t['url']
    for k in [0,int(t['offset'])+2*16934400]:
        h=head(get(url,k,23040))
        print([str(c) for c in h.cards if any(w in str(c).upper() for w in ['RAY','BIT ','FLAG','COSMIC','MASK'])][:12])
    with ThreadPoolExecutor(3) as pool:
        a=list(pool.map(retry,[t for t in read('predictxy.csv') if t['j']!='03']))
        save('again.csv',a)
        pairs=[(t,b) for t in a for b in [0,2]]
        z=list(pool.map(item,pairs))
    save('rerun.csv',[t for t,s in z])
    np.savez_compressed('again.npz',**{t['j']+str(t['b']):s.astype('f' if t['b']==0 else 'i') for t,s in z})
