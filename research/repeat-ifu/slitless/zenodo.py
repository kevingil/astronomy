from priority import *
if __name__=='__main__':
    with ThreadPoolExecutor(2) as p:out=list(p.map(get,[t for t in tasks() if t[0].startswith('zenodo')]))
    save('queries.csv',[r for r in read('queries.csv') if not r['key'].startswith('zenodo')]+[r for r,_ in out])
    save('matches.csv',[r for r in read('matches.csv') if not r['key'].startswith('zenodo')]+[r for _,lst in out for r in lst])
