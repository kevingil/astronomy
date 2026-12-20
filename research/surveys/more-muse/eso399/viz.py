from gather import *
def extract():
    rows=[]
    p=dest/'opt2-vizus'
    assert hashlib.sha256(p.read_bytes()).hexdigest()==read('north-queries.csv')[0]['sha']
    for line in p.read_text().splitlines():
        if line.startswith('#Name: '):name=line[7:]
        if line.startswith('#Title: '):title=line[8:]
        if not line or line[0]=='#':continue
        try:sep,a,b=[float(k) for k in line.split('\t')[:3]]
        except ValueError:continue
        rows.append(dict(sep=sep,ra=a,dec=b,table=name,title=title,entry=' '.join(line.split('\t')[3:])[:170]))
    save('viz.csv',sorted(rows,key=lambda t:t['sep']))
if __name__=='__main__':extract()
