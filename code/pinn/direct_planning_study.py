"""Conservation, shared-link, and causal-history audits for numerical missions."""

import numpy as np


def audit(md,a,case):
    from .joint_event_sim import CODECS
    mass=a['masses'];trap=getattr(np,'trapezoid',np.trapz)
    assert np.isclose(float(trap(mass,dx=.05)),md['metrics']['A'],atol=1e-10)
    assert mass[-1]==md['metrics']['terminal_mass'];assert float(abs(a['balances']).max())<1e-8;assert np.min(a['capacities'])>=-1e-10;assert np.min(a['final_field'])>=-1e-10
    assert np.all(a['velocities'][~a['valid']]==0.)
    bits={};total=0
    for p in md['packets']:
        blob=bytes.fromhex(p['hex']);assert p['bits']==8*(len(blob)+28);assert len(blob)==CODECS[p['kind']].size
        assert p['generated']<=p['start']+1e-9 and p['end']<=int(np.floor(p['start']+1e-9))+1+1e-9;assert p['end']<=case['T']+1e-9
        n=int(np.floor(p['start']+1e-9));bits[n]=bits.get(n,0)+p['bits'];total+=p['bits']/8
    assert max(bits.values(),default=0)<=case['B'];assert total==md['metrics']['task_IP_bytes'];assert np.isclose(md['metrics']['A']+.0003*total,md['metrics']['J'])
    assert all(q['max_arrival']<=q['at']+1e-9 for q in md['queries']);assert all(len(q['action'])==6 and q['action'][5] in [.5,1.,2.] for q in md['queries'])
    return True
