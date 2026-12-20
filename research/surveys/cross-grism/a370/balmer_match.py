from match import *
if __name__=='__main__':
    cat=table(folder/'catalog.csv')
    g=coords(table('motion.csv')[:1])
    known=coords(cat)
    for label in ['two-line','supported']:
        if not Path(label+'.csv').exists():continue
        rows=table(label+'.csv')
        c=coords(rows)
        idx,sep,_=c.match_to_catalog_sky(known)
        out=[]
        for r,i,d,s in zip(rows,idx,sep.arcsec,c.separation(g).arcsec):
            out.append(dict(trial=r['id'],sign=r['sign'],ra=r['ra'],dec=r['dec'],z=float(r['wave'])/.500824-1,support=r['support'],gaia=s,nearest=d,name=cat[i]['name'],label_id=cat[i]['id']))
            print(label,r['id'],r['sign'],r['support'],round(d,3),round(s,2))
        store(label+'-matches.csv',out)
