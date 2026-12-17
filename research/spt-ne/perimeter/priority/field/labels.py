from segments import *
def collect():
    maps=read('secondary-dr1.csv')+read('secondary-q1.csv')
    with ThreadPoolExecutor(3) as pool:save('map-requests.csv',list(pool.map(request,maps)))
def evaluate():
    out=[]
    provenance={t['basic_download_data_oid']:t['observation_id_list'].strip('()').replace(' ','') for t in read('provenance.csv')}
    for k in ['seg','secondary-dr1','secondary-q1']:
        for t in read(k+'.csv'):
            oid=t['segmentation_map_oid']
            path=Path(f'seg-{oid}.fits')
            if not path.exists():continue
            ref=next(r for r in read('segment-tests.csv' if k=='seg' else 'map-requests.csv') if r['oid']==oid and not r['error'])
            assert hashlib.sha256(path.read_bytes()).hexdigest()==ref['sha']
            d,h=fits.getdata(path,header=True)
            w=WCS(h)
            pix=w.all_world2pix([[ra,dec],bg],0)
            def at(p):
                x,y=np.rint(p).astype(int)
                return int(d[y,x])
            a,b=map(at,pix)
            if k=='secondary-q1':
                tag='q1'
                rows=read('merq1.csv')
            else:
                tag='deep_survey' if k=='seg' else 'wide_survey' if oid=='13001' else 'deep_visits'
                rows=[r for r in read('details-'+tag+'.csv') if provenance[r['basic_download_data_oid']]==t['observation_id_list']]
            row=next(r for r in rows if sep(r.get('ra',r.get('right_ascension')),r.get('dec',r.get('declination')))<1.5)
            yes=0
            for r in rows:
                x,y=w.all_world2pix(float(r.get('ra',r.get('right_ascension'))),float(r.get('dec',r.get('declination'))),0)
                yes+=at((x,y))==int(r['segmentation_map_id'])
            out.append(dict(reduction=tag,oid=oid,observations=t['observation_id_list'],object_id=row['object_id'],catalog=row['segmentation_map_id'],fg=a,bg=b,area=row['segmentation_area'],pixels=(d==b).sum(),matches=yes,checked=len(rows)))
    save('labels.csv',out)
    print(len(out),sum(t['fg']==t['bg']==int(t['catalog']) for t in out))
if __name__=='__main__':
    if not Path('map-requests.csv').exists():collect()
    evaluate()
