from archive import *
import asdf,gwcs,struct
def part(t,lo,hi):
    r=requests.get(product(t),headers={'Range':f'bytes={lo}-{hi}'},timeout=90)
    r.raise_for_status()
    assert r.status_code==206 and r.headers['Content-Range'].startswith(f'bytes {lo}-'),r.headers.get('Content-Range')
    return r.content,int(r.headers['Content-Range'].split('/')[-1])
def inspect(t):
    h,n=part(t,0,524287)
    pos=h.index(b'\xd3BLK')
    tail=part(t,n-4096,n-1)[0]
    ind=tail.split(b'#ASDF BLOCK INDEX')[-1]
    offsets=[int(x) for x in re.findall(rb'- (\d+)',ind)]
    print(n,pos,offsets,tail[-170:],flush=True)
    if offsets:
        i=9 if t['calib_level']=='2' else 0
        print(part(t,offsets[i],offsets[i]+60)[0])
    if t['calib_level']=='3':print(h[:pos][-880:])
if __name__=='__main__':
    with ThreadPoolExecutor(2) as pool:list(pool.map(inspect,read('images.csv')[:2]))
