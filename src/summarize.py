import glob
import json
import os
import pandas as pd

pd.set_option('display.width', 250)
pd.set_option('display.max_columns', 30)

# 1) Chi phi / thoi gian / do chinh xac chuan hoa: mot hang cho moi lan chay LLM
rows = []
for f in sorted(glob.glob('results/*_stats.json')):
    s = json.load(open(f))
    s['file'] = os.path.basename(f).replace('_stats.json', '')
    rows.append(s)
if rows:
    cost = pd.DataFrame(rows)
    cols = [c for c in ['file', 'model', 'lines', 'llm_lines', 'calls', 'fallbacks', 'pt', 'ct', 'sec',
                        'wall_sec', 'hit_rate', 'usd', 'PA', 'GA'] if c in cost.columns]
    cost = cost[cols]
    print('=== CHI PHI / THOI GIAN / PA, GA (moi lan chay LLM) ===')
    print(cost.round(3).to_string(index=False))
    cost.to_csv('results/summary_cost.csv', index=False)

# 2) Phat hien bat thuong: gop cac lan chay _run1.._run3 thanh trung binh va do lech chuan
if os.path.exists('results/detect_log.csv'):
    d = pd.read_csv('results/detect_log.csv', header=None,
                    names=['ds', 'file', 'P', 'R', 'F1', 'AUC', 'AP', 'n_tpl'])
    d = d.drop_duplicates(['ds', 'file'], keep='last')
    d['method'] = d['file'].str.replace(r'_run[0-9]+', '', regex=True)
    g = d.groupby(['ds', 'method'])[['P', 'R', 'F1', 'AUC', 'AP']].agg(['mean', 'std'])
    g.insert(0, 'so_lan', d.groupby(['ds', 'method']).size())
    print()
    print('=== PHAT HIEN BAT THUONG (trung binh, do lech chuan) ===')
    print(g.round(4).to_string())
    g.to_csv('results/summary_detect.csv')