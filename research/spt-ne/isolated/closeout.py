from finalize import *
from retryfinal import read
def audit():
    ds=read('distances.csv')+read('additional-distances.csv')
    ms=read('prior-matches.csv')+read('additional-matches.csv')+read('ned-result.csv')
    m={(t['target'],t['catalog']):t for t in ms}
    assert len(ds)==len(set(t['name'] for t in ds))==54
    assert len(m)==len(ms)==79
    assert all((t['name'],'NED') in m for t in ds)
    outcomes={
    'ACT 200':('Priority open','Compact gas knot. Separate host and lensing unclear.'),
    'ACT 192':('Priority open','Apparent optical elongation 0.43 x 0.27 arcsec. Y and J support a counterpart.'),
    'ACT 4':('Association open','Repeat emission peak. No reliable optical core.'),
    'SPT A':('Prior lens field','Resolved gas region. Shared source with B unproven.'),
    'SPT B':('Spiral previously flagged','Gas region by a known spiral. Identity with A unproven.'),
    'SPT 226':('Nearby UV entry','Unresolved gas. No distinct optical host.'),
    'SPT 379':('Priority open','Compact 7059 A emission. Also internal trial 225. No persistent optical host.'),
    'SPT 318':('Flagged Q1 detection nearby','Compact 7025 A emission. No secure stellar counterpart.'),
    'SPT 186':('Priority open','Compact 7025 A emission. Association with 318 unproven.'),
    'SPT 242':('Prior Euclid detection','Resolved light peak and gas. Brighter projected neighbor at a higher redshift.'),
    'SPT 84':('Prior Euclid detection','Resolved visible light with oxygen and Balmer emission.'),
    'SPT 89':('Prior Euclid detection','Broader than local compact references. Absorption identity uncertain.'),
    'SPT 95':('Region previously highlighted','Arc region. Intrinsic component geometry uncertain.'),
    'J0454 SW':('Priority open','Compact line emission seen in one visit. No resolved independent host.'),
    'E0489':('Priority open','Single emission line. Roman counterpart unconfirmed.'),
    'E0525 B':('Priority open','Repeated feature. Roman continuum inconsistent across dates.'),
    'COSMOS 676074 outskirts':('Known galaxy','Continuous galaxy light. No second core.'),
    'REBELS north':('Component identity open','Two close peaks. Separate extent uncertain.'),
    'J0224 west':('Priority open','Gas peak distinct from quasar nucleus. Separate galaxy unproven.'),
    'J0148 peak 8':('Association open','Northeast gas and light peak. Could share the host of JWST 5988.'),
    'Carousel Lens optical 2':('Priority open','Compact optical knot. Stellar extent unresolved.'),
    'J1319 southeast':('Known companion complicates attribution','Gas offset. No distinct host established.'),
    'SPT northeast 14 and 236':('Association open','Extended gas near other emitters. See southern plume.'),
    'SPT J0411 northeast southern plume':('Known galaxy nearby','Extended gas with a velocity gradient. Same investigation as 14 and 236.'),
    'SPT northeast 116':('Association open','Gas peak without distinct stellar center.'),
    'ESO 399-20 northern knot':('Known host','Consistent with host rotation.'),
    'ACT J0414 trials 228–230':('Known object nearby','Line peaks. Possible oxygen pair.')}
    cases={r['id']:r for r in read('../../cases.csv')}
    rows=[]
    for t in ds:
        k=t['name']
        if k in outcomes:n,desc=outcomes[k]
        elif k.startswith('DESI pair'):n,desc='Both already cataloged','Reported pair redshift only. Catalog estimates differ. Physical binding unconfirmed.'
        elif cases[k]['track']=='X-ray':n,desc='Priority unconfirmed','X-ray candidate. Counterpart and intrinsic type unconfirmed.'
        else:n,desc='Priority unconfirmed',cases[k]['decision']
        row=dict(name=k,ra=t['ra'],dec=t['dec'],novelty=n,form=desc,basis=t['status'],redshift=t['z'],luminosity_distance_Gpc=t['DL_Gpc'],lookback_Gyr=t['lookback_Gyr'])
        if t['z']:
            assert abs(float(t['DL_Gpc'])-Planck18.luminosity_distance(float(t['z'])).value/1000)<.00006
            assert abs(float(t['lookback_Gyr'])-Planck18.lookback_time(float(t['z'])).value)<.00006
        else:assert not t['DL_Gpc'] and not t['lookback_Gyr']
        if t['status']=='conditional':row['basis']='HYPOTHESIS ONLY'
        for cat in ['NED','SIMBAD']:
            q=m.get((k,cat))
            row[cat+'_within_1arcsec']=q['within1'] if q else 'unavailable'
            row[cat+'_nearest_arcsec']=round(float(q['sep']),3) if q and q['sep'] else ''
            if q and q['sep']:
                dist=SkyCoord(float(t['ra']),float(t['dec']),unit='deg').separation(SkyCoord(float(q['ra']),float(q['dec']),unit='deg')).arcsec
                assert abs(dist-float(q['sep']))<.00001
        rows.append(row)
    assert len(read('q318-other.csv'))==26 and max(float(t['all']) for t in read('q318-other.csv'))<2.5
    assert all(int(t['above'])==0 and int(t['n'])==1502 for t in read('q318-field.csv'))
    assert all(float(t['score'])<1.5 for p in ['q318-light.csv','q186-light.csv'] for t in read(p) if t['id'] in ('318','186'))
    assert all(0<int(t['n'])<500 for t in read('prior-log.csv'))
    for p in Path('.').glob('q318.sha256'):
        for line in p.read_text().splitlines():
            h,f=line.split('  ');assert hashlib.sha256(Path(f).read_bytes()).hexdigest()==h
    return rows
if __name__=='__main__':
    rows=audit();save('../../confirmation.csv',rows)
    print(len(rows),'positions and',sum(r['SIMBAD_within_1arcsec']!='unavailable' for r in rows),'SIMBAD checks')
