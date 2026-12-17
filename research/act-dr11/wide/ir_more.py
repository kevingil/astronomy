from ir import *
def more():
    jobs=[]
    for z in read('irstations.csv'):
        tab=z['table_name']
        if tab.endswith('_visits'):continue
        jobs.append((tab.replace('.','-'),f"SELECT TOP 500 source_id,ra_obj AS ra,dec_obj AS dec FROM {tab} WHERE 1=CONTAINS(POINT('ICRS',ra_obj,dec_obj),CIRCLE('ICRS',63.5507,-46.208,0.0037))"))
    with ThreadPoolExecutor(3) as pool:save('ir-more.csv',list(pool.map(getlist,jobs)))
    rows=nearest()
    xy=coor(read('early.csv'))
    for t in read('ir-more.csv'):
        if not t['n'] or int(t['n'])==0:continue
        a=read(t['key']+'.csv')
        for i in (0,4,17):
            d,j=cKDTree(coor(a)).query(xy[i])
            v=a[j]
            rows.append(dict(id=i,survey=t['key'],dist=d,obj=v['source_id'],ra=v['ra'],dec=v['dec'],z='',n=len(a)))
    save('prior.csv',rows)
if __name__=='__main__':more()
