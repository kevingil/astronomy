"""Sensitivity to the smaller of the two retained template integrals."""
from deblend import *
rows=table('deblend-raw.csv')
out=[]
for r in table('deblend.csv'):
    if r['stage']!='all' or r['peak']!='north':continue
    group=[q for q in rows if all(r[k]==q[k] for k in ['program','axis','model'])]
    for limit in [.7,.8]:
        vals=defaultdict(list)
        for q in group:
            if float(q['coverage'])>=limit:vals[q['wave']].append(float(q['north']))
        sky=[np.median(v) for l,v in vals.items() if float(l) in controls and len(v)>=4]
        v=vals[str(targets[r['line']])]
        m=np.median(v)
        out.append(dict(**{k:r[k] for k in ['program','axis','model','line']},minimum=limit,n=len(v),controls=len(sky),higher=sum(sky>=m),contrast=(m-np.median(sky))/mad(sky,scale='normal')))
store('retained.csv',out)
