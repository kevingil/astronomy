from selectpeaks import *
def rank():
    out=[]
    for key in fields:
        measurements={(r['trial'],r['line'],r['stage']):r for r in read(key+'-maps.csv')}
        for t in read('triage.csv'):
            if key!=t['key']:continue
            def value(label,stage,col,default):
                r=measurements[t['trial'],label,stage]
                return float(r[col]) if r[col] else default
            near=min(float(t[s]) for s in ['mer','dr11','prior'])
            rows=[]
            for label in ['main','support']:
                da,db=[value(label,s,'r',99) for s in ('early','late')]
                r=value(label,'all','r',99)
                h=value(label,'all','height',0)
                f=value(label,'all','bound',1)
                rows.extend([da,db,r,h,f])
            ma,mb,m,mh,mf,sa,sb,s,sh,sf=rows
            keep=int(max(ma,mb)<.36 and m<.28 and s<.38 and min(mh,sh)>2.5 and not (mf or sf))
            out.append(dict(field=key,trial=t['trial'],id=t['id'],z=t['z'],family=t['family'],near=near,main=m,early=ma,late=mb,support=s,snr1=mh,snr2=sh,bound=int(mf or sf),keep=keep))
    save('review.csv',out)
    for r in out:
        if r['keep'] or (r['near']>.35 and r['main']<.32 and r['support']<.5):
            print(r['keep'],r['field'],r['id'],r['z'],r['family'],' '.join('%.2f'%r[c] for c in ['near','main','early','late','support','snr1','snr2']))
if __name__=='__main__':rank()
