import pandas as pd
from pathlib import Path
groups=pd.read_csv('groups.csv')
weights={str(key):int(count) for key,count in zip(groups.segment,groups.n)}
pairs=list(weights.items())
total=sum(weights.values())
for key,count in pairs:
    if count<=0: raise ValueError('Empty segment')
print('Sample variance of group sizes',round(groups.n.var(),3))
print('Probability of first group under uniform row sampling',round(pairs[0][1]/total,4))
print('Most frequent groups',[k for k,n in pairs if n==max(weights.values())])
print('Unique labels',len(set(weights)))