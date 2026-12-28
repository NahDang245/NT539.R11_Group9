"""Bang so sanh cac bien the prompt x cac mo hinh tren bo 2.000 dong -> results/final_prompt.csv
Chay (tu thu muc goc NT539): python src/prompt_table.py"""
import json
import os

import pandas as pd

R = 'results/'
# (ten hien thi, {bien the prompt: tag cua file ket qua}); 'few' dung lai cac lan chay da co
MODELS = [
    ('Llama3.2:3b', {'zero': 'l3s_zero', 'few': 'l3s_cache', 'rules': 'l3s_rules'}),
    ('Qwen2.5-7B', {'zero': 'q7_zero', 'few': 'q7_cache', 'rules': 'q7_rules'}),
    ('Gemma3:4b', {'zero': 'g3_zero', 'few': 'g3_cache', 'rules': 'g3_rules'}),
    ('gpt-oss-20b (chi few-shot)', {'few': 'llm'}),
]
NAME = {'zero': 'zero-shot', 'few': 'few-shot (mặc định)', 'rules': 'few-shot + quy tắc'}

rows = []
for ds in ('hdfs', 'bgl'):
    for model, tags in MODELS:
        for p, tag in tags.items():
            f = R + '%s_2k_%s_stats.json' % (ds, tag)
            if not os.path.exists(f):
                continue
            s = json.load(open(f))
            rows.append({'bo': ds, 'mo_hinh': model, 'prompt': NAME[p], 'PA': round(s['PA'], 4), 'GA': round(s['GA'], 4),
                         'so_lan_goi': s['calls'], 'token': s['pt'] + s['ct'], 'giay': round(s['sec'], 1),
                         'fallback': s['fallbacks']})
if not rows:
    raise SystemExit('Chua co file *_2k_*_stats.json nao. Chay llm_parser.py 2k truoc.')
t = pd.DataFrame(rows)
t.to_csv(R + 'final_prompt.csv', index=False)
pd.set_option('display.width', 220)
print(t.to_string(index=False))