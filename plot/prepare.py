"""Extract only data needed for the two figures and Table 3, from the frozen result summaries."""
from pathlib import Path
import json
import sys
import csv

here = Path(__file__).resolve().parent
source = Path(sys.argv[1]) if len(sys.argv) > 1 else here.parent/'results'
def read(name):
    return json.loads((source / ('r6_' + name + '.json')).read_text(encoding='utf8'))
t = read('recomputed_r5_tahoe')
ext = read('external_validation')['tahoe_suiteI_in_study']
b5 = read('round3_addendum')['block5_symmetric_calibration_and_ap_jaccard']
points, components, calibrated, external, transfer = [], [], [], [], []
cv = t['tahoe']['grouped_cv_5x100']
ws = t['tahoe_budget_sweep_and_implicit_weights']['prop22_5seed_equal_line']
for pool, k, w in [('F-9','pool9_table1_all','R_N'), ('F-4','pool4_independent_archs',None), ('F-2','pool2_O_DirectMLP','O_B')]:
    points.append(['Tahoe',pool,cv[k]['mean_extra_hits_p10_vs_brier'],None,ws[w]['share_le_10_pct'] if w else None])
si = ext['isolated_50_50_posthoc']['I-5']
points.append(['Tahoe','I-5',si['extra_hits'],si['ci95'],None])

def calibration(name,pool,data):
    obj = data[pool]['calibrators']
    a,b = [obj[method]['asymmetric_p10_winner_diagnostics'] for method in ('platt2_S','logit_logn3_S')]
    for d in a,b:
        assert d['max_row_ap_shift'] == d['max_row_p10_shift'] == 0 and d['top10_jaccard_min']==1
    calibrated.append([name,pool,a['brier_before'],a['brier_after'],b['brier_after'],a['brier_m_brier_raw']])

for pool in ('F-9','F-2'):
    calibration('Tahoe',pool,b5['tahoe_5050'])
for short, key in [('Norman19','norman19_raw'),('Sci-Plex3','sciplex3_raw')]:
    d=read(key)['result']
    for pool in ('F-9','F-4','I-5','F-2','I-4'):
        v = d['isolated_S_to_E'][pool]['by_budget']['k=10']
        mb, ma, mk = [v['selected_by_'+m] for m in ['brier','ap','pk']]
        z = v['extra_hits_pk_vs_brier']
        assert abs(z - 10*(v['eval_pk_by_model'][mk]-v['eval_pk_by_model'][mb])) < 1.e-10
        assert abs(v['delta_brier_pk_vs_brier']-(v['eval_brier_by_model'][mk]-v['eval_brier_by_model'][mb]))<1.e-10
        external.append([short,pool,mb,ma,mk,z,v['ci_pk_vs_brier'],v.get('ci_bonf6_pk_vs_brier'),v['extra_hits_ap_vs_brier'],v['delta_brier_pk_vs_brier'],v['ci_delta_brier']])
        if pool in ('F-2','I-4'):continue
        de = v['prop22_5seed_on_E']
        p = [de[k] for k in ('delta_rate_5seed','spread_shape_5seed','order_term_5seed','delta_brier_5seed')]
        assert abs(sum(p[:3])-p[-1])<1.e-10 and abs(p[-1]-v['delta_brier_pk_vs_brier'])<1.e-10
        points.append([short,pool,z,v['ci_pk_vs_brier'],de['top10_weight_share_pct'] if mb!=mk else None])
        if mb != mk:
            components.append([short,pool,*p])
            calibration(short,pool,b5[key])
    for pair, v in d['tahoe_selection_transfer_full'].items():
        transfer.append([short,pair,v['extra_hits_at_10'],v['ci95_extra_hits'],v['delta_brier'],v['ci95_delta_brier']])
with (source/'tahoe_budget_sweep_r6.csv').open(encoding='utf8') as fh:
    sweep=[{k:float(v) for k,v in x.items() if k in ('k','N','O','B','M','I')} for x in csv.DictReader(fh)]
assert [len(t) for t in (points,components,calibrated,external,transfer,sweep)] == [10,5,7,10,4,12]
assert sum(x[7] and x[7][0]>0 or False for x in external) == 5
assert sum(bool(x[7]) and x[6][0]>0 and x[10][0]>0 for x in external) == 4
(here/'values.json').write_text(json.dumps(dict(points=points,components=components,calibrated=calibrated,external=external,transfer=transfer,sweep=sweep),indent=2)+'\n',encoding='utf8')
print('Verified score and hit differences, all primary decompositions, calibration invariants and input counts.')

