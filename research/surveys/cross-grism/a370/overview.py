from prep import *
def nearest(q,cat):
    return min((t for t in cat if t['trial']==q['id']),key=lambda t:float(t['sep']))
if __name__=='__main__':
    cat=table('matches.csv')
    rows=[]
    for q in table('results.csv'):
        t=nearest(q,cat)
        r=dict(trial=q['id'],sign=q['sign'],ra=q['ra'],dec=q['dec'],z=q['z'],oxygen=q['oxygen'],hydrogen=q['hydrogen'],R_Ha=q['R_Ha'],C_Ha=q['C_Ha'],repeat=q['repeat'],sep=t['sep'],name=t['name'],label=t['id'])
        rows.append(r)
        if r['repeat']=='1' or (r['sign']=='1' and float(r['sep'])>.15):print(r['trial'],r['repeat'],round(float(r['sep']),3),round(float(r['R_Ha']),2),round(float(r['C_Ha']),2))
    store('summary.csv',rows)
