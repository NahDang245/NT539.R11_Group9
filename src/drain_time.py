"""Do thoi gian chay Drain tren 10.000 dong dau cua moi bo -> results/drain_time.csv
Chay: python src/drain_time.py   (tu thu muc goc NT539)"""
import time
import pandas as pd
from drain_parser import run_drain

rows = []
for ds, extra in (('hdfs', False), ('bgl', False), ('bgl', True)):
    c = pd.read_csv(f'data/processed/{ds}_lines.csv', keep_default_na=False)['content'].astype(str).tolist()[:10000]
    t0 = time.perf_counter()
    run_drain(c, ds, extra)
    sec = time.perf_counter() - t0
    rows.append({'bo': ds, 'bien_the': 'doi so' if extra else 'mac dinh', 'dong': len(c), 'sec': round(sec, 3)})
    print(rows[-1])
pd.DataFrame(rows).to_csv('results/drain_time.csv', index=False)
