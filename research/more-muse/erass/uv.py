from blue import *
from scipy.ndimage import maximum_filter
from astropy.constants import c as lightspeed
C=lightspeed.to_value('km/s')
def air(l):
    q=(1.e4/l)**2
    return l/(1+1.e-8*(8342.13+2406030/(130-q)+15997/(38.9-q)))
groups=[[1548.204,1550.781],[1640.42],[1660.81,1666.15],[1906.683,1908.734]]
def find():
    d=stack(early,'discover.csv')
    out=[]
    for s in [1,-1]:
        a=d*s
        for k,i,j in np.argwhere((a>=5)&(a==maximum_filter(a,(5,5,5)))):
            l=4800+1.25*k
            for dv in [0,150,300,450]:
                z=l/air(1215.67*(1+3.0)) *4/(1+dv/C)-1
                if not 3<=z<=5.3:continue
                z=l/air(1215.67*(1+z))*(1+z)/(1+dv/C)-1
                vals=[]
                for ls in groups:
                    members=[]
                    for line in ls:
                        h=int(round((air(line*(1+z))-4800)/1.25))
                        if 0<=h<len(a):members.append((a[h,i,j],h,line))
                    if members:vals.append(max(members))
                if len(vals)<2:continue
                (u,p,l1),(v,r,l2)=sorted(vals,reverse=True)[:2]
                if u<2 or v<1.5:continue
                ra,dec=w.all_pix2world(j,i,0)
                dist,n=tree.query([j,i])
                out.append(dict(sign=s,i=i,j=j,k=k,ra=float(ra),dec=float(dec),wave=l,z=z,dv=dv,alpha=a[k,i,j],line1=l1,p=p,early1=u,line2=l2,r=r,early2=v,sep=step*dist,label=cat[n]['label'],score=min(10,a[k,i,j])+u+v))
    rows=[]
    for t in sorted(out,key=lambda r:-r['score']):
        if any(q['sign']==t['sign'] and abs(q['k']-t['k'])<=5 and np.hypot(q['i']-t['i'],q['j']-t['j'])<3.1 for q in rows):continue
        rows.append(dict(id=len(rows),**t))
    if rows:save('uv.csv',rows)
    else:Path('uv.csv').write_text('id,sign,i,j,k,ra,dec,wave,z,dv,alpha,line1,p,early1,line2,r,early2,sep,label,score\n')
    print(len(rows))
