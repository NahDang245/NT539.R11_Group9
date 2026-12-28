import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

# Kiem tra: cac block bat thuong bi bo sot co that su "giong het" block binh thuong khong?
lines = pd.read_csv('results/hdfs_drain.csv', keep_default_na=False)          # lid, template
raw = pd.read_csv('data/processed/hdfs_lines.csv', keep_default_na=False)     # lid, content
mem = pd.read_csv('data/processed/hdfs_members.csv')
lab = pd.read_csv('data/processed/hdfs_labels.csv').set_index('group')

df = mem.merge(lines, on='lid')
X = pd.crosstab(df['group'], df['template']).reindex(lab.index, fill_value=0)
tr = lab.index[lab['split'] == 'train']
te = lab.index[lab['split'] == 'test']
vocab = X.loc[tr].columns[X.loc[tr].sum() > 0]
Xl = np.log1p(X[vocab])
clf = LogisticRegression(class_weight='balanced', max_iter=2000)
clf.fit(Xl.loc[tr], lab.loc[tr, 'y'])
pred = pd.Series(clf.predict(Xl.loc[te]), index=te)
y = lab.loc[te, 'y']

# Chu ky = vector dem template cua block (neu hai block co chu ky giong het nhau
# thi bat ky bo phan loai nao dua tren so dem cung khong tach duoc chung)
sig = X.apply(lambda r: tuple(r.values), axis=1)
normal_sigs = set(sig[lab['y'] == 0])
fn = [g for g in te if y[g] == 1 and pred[g] == 0]
anom = lab.index[lab['y'] == 1]
print('Block bat thuong bi bo sot (FN): %d' % len(fn))
print('  trong do vector dem giong het mot block binh thuong: %.1f%%' % (sig.loc[fn].isin(normal_sigs).mean() * 100))
print('Moi block bat thuong (train+test): %.1f%% co vector dem trung mot block binh thuong' % (sig.loc[anom].isin(normal_sigs).mean() * 100))

content = raw.set_index('lid')['content']
tpl = lines.set_index('lid')['template']


def show(g, title):
    print()
    print('=== ' + title + ': ' + str(g) + ' ===')
    for lid in mem.loc[mem['group'] == g, 'lid']:
        print('%7d  %s' % (lid, content[lid][:115]))


for g in fn[:2]:
    show(g, 'BAT THUONG bi bo sot')
    same = [h for h in te if y[h] == 0 and sig[h] == sig[g]]
    if same:
        show(same[0], 'BINH THUONG cung vector dem')