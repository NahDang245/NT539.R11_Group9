"""So sanh Drain va LLM (co cache) tren bo 2k theo tung template dung -> results/compare_types_<ds>.csv
Chay: python src/compare_types.py hdfs   |   python src/compare_types.py bgl"""
import sys
import pandas as pd
from metrics import norm

if len(sys.argv) != 2 or sys.argv[1] not in ('hdfs', 'bgl'):
    sys.exit('Cach dung: python src/compare_types.py <hdfs|bgl>')
ds = sys.argv[1]
dr = pd.read_csv(f'results/{ds}_2k_drain.csv', keep_default_na=False)
ll = pd.read_csv(f'results/{ds}_2k_l3s_cache.csv', keep_default_na=False)
assert list(dr['content']) == list(ll['content']), 'hai file khong cung thu tu dong'

t = pd.DataFrame({'gt': dr['gt'],
                  'drain_dung': [norm(a) == norm(b) for a, b in zip(dr['gt'], dr['pred'])],
                  'llm_dung': [norm(a) == norm(b) for a, b in zip(ll['gt'], ll['pred'])]})
print(f'{ds}: ca hai dung {int((t.drain_dung & t.llm_dung).sum())} | chi Drain dung {int((t.drain_dung & ~t.llm_dung).sum())}'
      f' | chi LLM dung {int((~t.drain_dung & t.llm_dung).sum())} | ca hai sai {int((~t.drain_dung & ~t.llm_dung).sum())}')
g = t.groupby('gt').agg(so_dong=('gt', 'size'), drain_dung=('drain_dung', 'sum'), llm_dung=('llm_dung', 'sum'))
g['llm_tru_drain'] = g['llm_dung'] - g['drain_dung']
g = g.sort_values('llm_tru_drain')
g.to_csv(f'results/compare_types_{ds}.csv')
print('LLM kem Drain nhat:'); print(g.head(5).to_string())
print('LLM hon Drain nhat:'); print(g.tail(5).to_string())
