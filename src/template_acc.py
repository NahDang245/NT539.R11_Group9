import sys
import pandas as pd
from metrics import norm

# Ti le TEMPLATE dung (moi template trong dap an tinh 1 lan), bo sung cho PA tinh theo dong.
# Mot template dap an "dung" neu MOI dong thuoc template do deu duoc chuan hoa ra dung template do.
# Cach chay: python src/template_acc.py results/a_2k_x.csv results/b_2k_y.csv ...
print('%-34s %8s %8s %9s %8s' % ('file', 'so_tpl', 'tpl_dung', 'ti_le_tpl', 'PA_dong'))
for path in sys.argv[1:]:
    d = pd.read_csv(path, keep_default_na=False)
    d['g'] = d['gt'].map(norm)
    d['ok'] = d['g'] == d['pred'].map(norm)
    per = d.groupby('g')['ok'].all()
    print('%-34s %8d %8d %9.3f %8.3f' % (path.split('/')[-1], len(per), int(per.sum()), per.mean(), d['ok'].mean()))