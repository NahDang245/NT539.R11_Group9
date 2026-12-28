import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

# Chan doan: cac block bat thuong bi bo sot (FN) co dac diem gi?
lines = pd.read_csv('results/hdfs_drain.csv', keep_default_na=False)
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

span = mem.groupby('group')['lid'].agg(['min', 'max', 'count']).reindex(lab.index)
res = pd.DataFrame({'y': y, 'pred': pred}).join(span)
cond = [(res.y == 1) & (res.pred == 1), (res.y == 1) & (res.pred == 0), (res.y == 0) & (res.pred == 1)]
res['kind'] = np.select(cond, ['TP', 'FN', 'FP'], default='TN')
last = mem['lid'].max()
res['gan_cuoi'] = res['max'] > 0.95 * last      # block co dong cuoi sat cuoi tap du lieu (co the bi cat do)

pd.set_option('display.width', 200)
print('So dong moi block, theo loai:')
print(res.groupby('kind')['count'].describe().round(1))
print()
print('Ti le block co dong cuoi nam o 5% cuoi tap du lieu:')
print(res.groupby('kind')['gan_cuoi'].mean().round(3))
print()
print('Template quan trong nhat (he so LR lon nhat):')
w = pd.Series(clf.coef_[0], index=vocab).sort_values(ascending=False)
pd.set_option('display.max_colwidth', 100)
print(w.head(8).round(2).to_string())