import sys
import pandas as pd

ds = sys.argv[1]   # hdfs hoac bgl
used = set(pd.read_csv('data/raw/' + ds.upper() + '_2k.log_structured.csv', keep_default_na=False)['Content'])
d = pd.read_csv('data/processed/' + ds + '_lines.csv', keep_default_na=False)
d = d[~d['content'].isin(used)]
pd.set_option('display.max_colwidth', 150)
print(d.sample(40, random_state=1)['content'].to_string())