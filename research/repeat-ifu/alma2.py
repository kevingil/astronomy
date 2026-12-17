from alma import *
from concurrent.futures import ThreadPoolExecutor
cubes.read=lambda path:read('../next/alma.csv')
def one(t):
    label=t['url'].split('member.uid___A001_')[1].split('.')[0]
    t=dict(t,name=label+'-'+t['name'])
    r=cubes.one(t,('small',36.11042,-47.19147,.00065) if label.startswith('X1590') else ('west',36.11022,-47.19147,.00096))
    return r

if __name__=='__main__':
    if not (root/'alma-links.csv').exists():
        sources=[t for item in read('alma.csv') if abs(float(item['frequency'])-252.69)<1.5 and item['obs_release_date'][:10]<='2026-12-17' for t in links.links(item) if 'cube.I.pbcor.fits' in t['url']]
        save('alma-links.csv',sources)
    with ThreadPoolExecutor(3) as pool:
        save('alma-cubes.csv',list(pool.map(one,read('alma-links.csv'))))
