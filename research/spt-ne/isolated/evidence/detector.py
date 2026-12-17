from geometry import *
def gethead(url,quad):
    start=17280+quad*3*16934400-2880*40
    a=get(url,start,2880*100)
    ix=[i for i in range(0,len(a),2880) if a[i:i+8]==b'XTENSION']
    assert len(ix)==1,(ix,quad)
    g=head(a[ix[0]:])
    return g,start+ix[0],hashlib.sha256(a).hexdigest()
def predictxy(job):
    i,j,url=job
    q=68 if j in ['00','01'] else 71
    g,offset,h=gethead(url,q)
    u,v=WCS(g).celestial.all_world2pix(ra,dec,0)
    print(j,q,g['EXTNAME'],offset,u,v,[(k,g[k]) for k in g if any(w in k for w in ['GAIN','MAG','ZERO'])][:5],flush=True)
    return dict(j=j,url=url,quad=q,name=g['EXTNAME'],offset=offset,u=u,v=v,sha=h)
if __name__=='__main__':
    with ThreadPoolExecutor(3) as pool:save('predictxy.csv',list(pool.map(predictxy,urls())))
