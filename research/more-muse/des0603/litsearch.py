from gather import *
sys.path.insert(0,'../erass')
from aliases import search
if __name__=='__main__':
    jobs=[('name','fulltext "DESJ0603" OR fulltext "DES J0603" OR fulltext "J0603−3558" OR fulltext "060357"'),('team','a Barone AND (title lens* OR title arc* OR title cluster*)'),('group','fulltext "16773" AND (title lens* OR title lenses OR title galaxies)'),('alias','fulltext "J0603.9" OR fulltext "0603-35" OR fulltext "0603$-$35"'),('erass','a Tubin AND (title quasar* OR title lens*)')]
    with ThreadPoolExecutor(2) as p:r=list(p.map(search,jobs))
    save('lit-query.csv',[t for t,_ in r])
    save('literature.csv',[t for _,items in r for t in items])
