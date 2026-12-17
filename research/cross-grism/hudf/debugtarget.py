from scan import *
q=table('trials.csv')[0]
ra,dec,l=[np.array([float(q[k])]) for k in ['ra','dec','wave']]
rows=[]
for t in records:
    a,b=frames[t['name']].all_world2pix(ra,dec,0,quiet=True)
    x,y=detector(t,ra,dec,l)
    if not (35<x<2013 and 35<y<2013):continue
    d=data(t['name'])
    u,v=np.rint([x[0],y[0]]).astype(int)
    rows.append(dict(name=t['name'],visit=t['visit'],axis=axis(t),direct_x=a[0],direct_y=b[0],projected_x=x[0],projected_y=y[0],nearest_contrast=d[v,u],interp=map_coordinates(d,[y,x],order=1)[0]))
store('projected.csv',rows)
