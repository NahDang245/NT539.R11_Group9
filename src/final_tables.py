"""Tao 3 bang cuoi cung cho bao cao: results/final_norm.csv, final_cost.csv, final_detect.csv
Chay: python src/final_tables.py   (tu thu muc goc NT539)"""
import json
import os
import pandas as pd
from metrics import pa, ga

pd.set_option('display.width', 250)
pd.set_option('display.max_columns', 30)

# --- CAU HINH: dien gia (USD / 1 trieu token) neu muon uoc tinh tien; de None thi bo qua ---
PRICE_IN, PRICE_OUT = None, None
# File thoi gian chay khong-cache cua BGL de dung trong bang chi phi (xac nhan lai _clean hay ban goc)
BGL_NOCACHE = 'bgl_full_l3s_nocache10000_clean'

R = 'results/'


def pa_ga(f):
    d = pd.read_csv(R + f, keep_default_na=False)
    return pa(d['gt'], d['pred']), ga(d['gt'], d['pred'])


# ---------- 1) Chuan hoa log tren bo 2k ----------
rows = []
for ds in ('hdfs', 'bgl'):
    items = [('Drain', f'{ds}_2k_drain.csv'), ('Drain + doi so', f'{ds}_2k_drain_extra.csv'),
             ('Llama3.2:3b co cache', f'{ds}_2k_l3s_cache.csv'), ('Llama3.2:3b khong cache', f'{ds}_2k_l3s_nocache.csv'),
             ('Qwen2.5:7b co cache', f'{ds}_2k_q7_cache.csv'),
             ('Gemma3:4b co cache', f'{ds}_2k_g3_cache.csv'),
             ('gpt-oss-20b (tham chieu)', f'{ds}_2k_llm.csv')]
    for name, f in items:
        if os.path.exists(R + f):
            p, g = pa_ga(f)
            rows.append({'bo': ds, 'phuong_phap': name, 'PA': round(p, 4), 'GA': round(g, 4)})
    for tag, mname in (('l3s', 'Llama3.2:3b'), ('q7', 'Qwen2.5:7b'), ('g3', 'Gemma3:4b')):
        runs = [pa_ga(f'{ds}_2k_{tag}_run{i}.csv') for i in (1, 2, 3) if os.path.exists(R + f'{ds}_2k_{tag}_run{i}.csv')]
        if runs:
            s = pd.DataFrame(runs, columns=['PA', 'GA'])
            rows.append({'bo': ds, 'phuong_phap': f'{mname} co cache, {len(runs)} lan (tb ± do lech)',
                         'PA': f"{s.PA.mean():.4f} ± {s.PA.std():.4f}", 'GA': f"{s.GA.mean():.4f} ± {s.GA.std():.4f}"})
norm_t = pd.DataFrame(rows)
norm_t.to_csv(R + 'final_norm.csv', index=False)
print('=== CHUAN HOA LOG (bo 2.000 dong) ===')
print(norm_t.to_string(index=False))

# ---------- 2) Chi phi tren 10.000 dong dau ----------
dtime = {}
if os.path.exists(R + 'drain_time.csv'):
    for _, r in pd.read_csv(R + 'drain_time.csv').iterrows():
        dtime[(r['bo'], r['bien_the'])] = r['sec']
rows = []


def cost_row(ds, name, s):
    tok = s['pt'] + s['ct']
    row = {'bo': ds, 'phuong_phap': name, 'so_lan_goi': s['calls'], 'dong_goi_LLM': s['llm_lines'],
           'token': tok, 'giay': round(s['sec'], 1), 'ti_le_dung_lai': round(s['hit_rate'], 4)}
    if PRICE_IN is not None:
        row['USD'] = round((s['pt'] * PRICE_IN + s['ct'] * PRICE_OUT) / 1e6, 4)
    return row


for ds, nc in (('hdfs', 'hdfs_full_l3s_nocache10000'), ('bgl', BGL_NOCACHE)):
    st = {k: json.load(open(R + f'{n}_stats.json')) for k, n in
          (('Llama3.2:3b co cache', f'{ds}_full_l3s_cache10000'), ('Llama3.2:3b khong cache', nc))}
    for name, s in st.items():
        rows.append(cost_row(ds, name, s))
    a, b = st['Llama3.2:3b khong cache'], st['Llama3.2:3b co cache']
    rows.append({'bo': ds, 'phuong_phap': 'Giam nho cache (Llama) (%)',
                 'so_lan_goi': round(100 * (1 - b['calls'] / a['calls']), 2),
                 'token': round(100 * (1 - (b['pt'] + b['ct']) / (a['pt'] + a['ct'])), 2),
                 'giay': round(100 * (1 - b['sec'] / a['sec']), 2)})
    for mtag, mname in (('q7', 'Qwen2.5:7b'), ('g3', 'Gemma3:4b')):
        qf = R + f'{ds}_full_{mtag}_cache10000_stats.json'
        if os.path.exists(qf):
            rows.append(cost_row(ds, mname + ' co cache', json.load(open(qf))))
    for (d, v), sec in dtime.items():
        if d == ds:
            rows.append({'bo': ds, 'phuong_phap': f'Drain ({v})', 'giay': round(sec, 2), 'so_lan_goi': 0, 'token': 0})
cost_t = pd.DataFrame(rows)
cost_t.to_csv(R + 'final_cost.csv', index=False)
print('\n=== CHI PHI (10.000 dong dau) ===')
print(cost_t.to_string(index=False))

# ---------- 3) Phat hien bat thuong ----------
d = pd.read_csv(R + 'detect_log.csv', header=None, names=['ds', 'file', 'P', 'R', 'F1', 'AUC', 'AP', 'n_tpl'])
d = d.drop_duplicates(['ds', 'file'], keep='last')
d['phuong_phap'] = d['file'].str.replace(r'_run[0-9]+', '', regex=True).str.replace('.csv', '', regex=False)
rows = []
for (ds, m), g in d.groupby(['ds', 'phuong_phap']):
    def f(c):
        sd = g[c].std()
        return f"{g[c].mean():.4f}" + (f" ± {sd:.4f}" if len(g) > 1 else '')
    rows.append({'chia': ds, 'phuong_phap': m, 'so_lan': len(g), 'P': f('P'), 'R': f('R'),
                 'F1': f('F1'), 'AUC': f('AUC')})
det_t = pd.DataFrame(rows)
det_t.to_csv(R + 'final_detect.csv', index=False)
print('\n=== PHAT HIEN BAT THUONG ===')
print(det_t.to_string(index=False))