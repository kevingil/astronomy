"""Compare the line amplitudes of the fitted point sources, without fitting a velocity offset."""
from controls import solve
from repeat95 import groups
from direct import *
rows=read('component-spectra.csv')
out=[]
for j in range(4):
    for kind in ['gas','bright']:
        v,f=np.array([[float(r['air']),float(r[kind])] for r in rows if int(r['block'])==j]).T
        for tag,ls in groups:
            lams=air(np.array(ls)*3.6627)
            flux=solve(lams,v,f)
            ctrl=[sum(solve(lams+k*1.25,v,f)) for k in range(-104,105) if abs(k)>16 and not (max(lams)+k*1.25+18>=5778 and min(lams)+k*1.25-18<=5990)]
            out.append(dict(block=j,component=kind,line=tag,blue=flux[0],red=flux[-1],total=sum(flux),contrast=(sum(flux)-np.median(ctrl))/mad(ctrl,scale='normal')))
save('compare.csv',out)
for kind in ['gas','bright']:
    for tag,_ in groups:
        print(kind,tag,[(round(r['total'],1),round(r['contrast'],2)) for r in out if r['line']==tag and r['component']==kind])
