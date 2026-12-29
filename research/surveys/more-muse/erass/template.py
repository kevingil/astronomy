from gather import *
if __name__=='__main__':
    for url in ['https://classic.sdss.org/dr7/algorithms/spectemplates/spDR2-023.fit','https://www.sdss.org/dr7/algorithms/spectemplates/spDR2-023.fit','https://classic.sdss.org/dr5/algorithms/spectemplates/spDR2-023.fit']:
        try:
            r=requests.get(url,timeout=35)
            r.raise_for_status()
            with fits.open(io.BytesIO(r.content)) as h:
                print(h[0].data.shape,h[0].header.get('OBJECT'),h[0].header.get('COEFF0'))
                print(h[0].header.tostring(sep='\n')[:1000])
            (dest/'sdss023.fit').write_bytes(r.content)
            save('template.csv',[dict(url=url,sha=hashlib.sha256(r.content).hexdigest())])
            break
        except Exception as e:print(str(e)[:140])
