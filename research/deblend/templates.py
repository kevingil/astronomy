from positions import *
if __name__=='__main__':
    urls=['https://classic.sdss.org/dr7/algorithms/spectemplates/spDR2-023.fit','https://classic.sdss.org/dr7/algorithms/spectemplates/spDR2-024.fit','https://data.sdss.org/sas/dr17/sdss/spectro/redux/26/templates/spEigenGal-55740.fits','https://data.sdss.org/sas/dr17/eboss/spectro/redux/v5_13_2/templates/spEigenGal-55740.fits']
    def fetch(job):
        j,url=job
        try:
            r=requests.get(url,timeout=35)
            print(j,r.status_code,len(r.content),flush=True)
            if r.ok and r.content[:6]==b'SIMPLE':
                with fits.open(io.BytesIO(r.content)) as hd:
                    print(j,hd[0].shape,hd[0].header.get('COEFF0'),flush=True)
                (cache/f'sdss-{j}.fits').write_bytes(r.content)
            return dict(id=j,url=url,status=r.status_code,sha=hashlib.sha256(r.content).hexdigest(),error='')
        except Exception as e:return dict(id=j,url=url,status='',sha='',error=str(e)[:100])
    with ThreadPoolExecutor(2) as pool:save('templates.csv',list(pool.map(fetch,enumerate(urls))))
