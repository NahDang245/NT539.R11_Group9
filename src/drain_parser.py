import os
import re
import sys
import time
import pandas as pd
from drain3 import TemplateMiner
from drain3.template_miner_config import TemplateMinerConfig
from metrics import pa, ga

PRE = {
    'hdfs': ['blk_(|-)[0-9]+', '(/|)([0-9]+[.]){3}[0-9]+(:[0-9]+|)(:|)'],
    'bgl': ['core[.][0-9]+'],
}

PRE_EXTRA = {
    'hdfs': [],
    'bgl': [r'\b0x[0-9a-fA-F]+\b', r'\b[0-9]+\b'],
}

def run_drain(contents, ds, extra=False):
    patterns = PRE[ds] + (PRE_EXTRA[ds] if extra else [])
    cfg = TemplateMinerConfig()
    cfg.drain_depth = 4
    cfg.drain_sim_th = 0.5
    tm = TemplateMiner(config=cfg)
    # drain3 ban moi dung add_log_message, ban cu dung add_message
    add = getattr(tm, 'add_log_message', None) or tm.add_message
    cids = []
    for c in contents:
        for p in patterns:
            c = re.sub(p, '<*>', c)
        cids.append(add(c)['cluster_id'])
    # Lay template CUOI CUNG cua moi cum (template doi trong luc chay)
    final = {cl.cluster_id: cl.get_template() for cl in tm.drain.clusters}
    return [final[i] for i in cids]

if __name__ == '__main__':
    # Cach chay: python src/drain_parser.py <2k|full> <hdfs|bgl> [extra]
    if len(sys.argv) not in (3, 4) or sys.argv[1] not in ('2k', 'full') or sys.argv[2] not in PRE:
        sys.exit('Cach dung: python src/drain_parser.py <2k|full> <hdfs|bgl> [extra]')
    mode, ds = sys.argv[1], sys.argv[2]
    extra = len(sys.argv) == 4 and sys.argv[3] == 'extra'
    suffix = '_extra' if extra else ''
    os.makedirs('results', exist_ok=True)
    t0 = time.perf_counter()
    if mode == '2k':
        d = pd.read_csv('data/raw/' + ds.upper() + '_2k.log_structured.csv', keep_default_na=False)
        pred = run_drain(d['Content'].astype(str).tolist(), ds, extra)
        gt = d['EventTemplate'].tolist()
        print(ds, 'Drain' + suffix + ' 2k: PA=%.3f GA=%.3f' % (pa(gt, pred), ga(gt, pred)))
        pd.DataFrame({'content': d['Content'], 'gt': gt, 'pred': pred}).to_csv(
            'results/' + ds + '_2k_drain' + suffix + '.csv', index=False)
    else:
        d = pd.read_csv('data/processed/' + ds + '_lines.csv', keep_default_na=False)
        pred = run_drain(d['content'].astype(str).tolist(), ds, extra)
        pd.DataFrame({'lid': d['lid'], 'template': pred}).to_csv(
            'results/' + ds + '_drain' + suffix + '.csv', index=False)
    print('Thoi gian: %.1f giay' % (time.perf_counter() - t0))