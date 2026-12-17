"""Inspect page 10 of Euclid Q1 XXXIII for prior identification. Output is temporary."""
from papers import *
r=next(t for t in read('lens-papers.csv') if t['key']=='2503.15330')
pdf=requests.get(r['url'],timeout=90).content
assert hashlib.sha256(pdf).hexdigest()==r['sha']
subprocess.run(['pdftoppm','-f','10','-l','10','-singlefile','-png','-scale-to-x','1380','-scale-to-y','-1','-H','1050','-','/tmp/astro-figure8'],input=pdf,check=True)
