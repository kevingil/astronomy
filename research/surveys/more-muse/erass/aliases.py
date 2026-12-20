from gather import *
sys.path.insert(0,'../preflight')
from lit import query
def search(x):
    try:return query(x)
    except Exception as e:return dict(search=x[0],url='',sha='',total=str(e)[:120]),[]
if __name__=='__main__':
    jobs=[('short','fulltext "0501-0733" OR fulltext "0501−0733" OR fulltext "0501$-$0733" OR fulltext "050129"'),('coord','fulltext "05:01:29.5" OR fulltext "05:01:29.4" OR fulltext "75.37257" OR fulltext "0501.4-0733"'),('cites','refersto recid 2649403'),('hst','fulltext "17444" AND (title lens* OR title quasar*)'),('des','fulltext "J0603.9-3558" OR fulltext "0603−3558" OR fulltext "0603$-$3558" OR fulltext "114.27K4"')]
    with ThreadPoolExecutor(2) as p:r=list(p.map(search,jobs))
    save('aliases.csv',[t for t,_ in r])
    save('papers.csv',[t for _,items in r for t in items])
