from verify_rows import *
def test():
    rows=read('q1-field.csv')
    p=coords()
    out=[]
    for k,(x,y) in p.items():
        ref=SkyCoord(x,y,unit='deg')
        d={}
        for group in ['00','01','02']:
            r=[t for t in rows if t['dither']==group]
            c=SkyCoord([float(t['ALPHA_J2000']) for t in r],[float(t['DELTA_J2000']) for t in r],unit='deg')
            a=c.separation(ref).arcsec
            j=a.argmin()
            d[group]=a[j]
        o=dict(target=k,ra=x,dec=y,**d,best=min(d.values()),n025=sum(v<.25 for v in d.values()))
        if k.startswith('s'):
            keep=[t for t in read(origin/'review.csv') if t['field']=='NE' and 's'+t['id']==k and t['keep']=='1']
            o['localized']=int(bool(keep))
            o['z']=keep[0]['z'] if keep else ''
        else:o.update(localized='',z='')
        out.append(o)
    save('earlier.csv',out)
    a=[t for t in out if t['target'].startswith('s')]
    for t in (a,[r for r in a if r['localized']]):
        print(len(t),sum(r['n025']>0 for r in t),sum(r['n025']>1 for r in t))
    print([(t['target'],t['z'],round(t['best'],3)) for t in a if t['localized']])
if __name__=='__main__':test()
