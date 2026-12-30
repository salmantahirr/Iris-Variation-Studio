import numpy as np
import pandas as pd
import sqlite3
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from zipfile import ZipFile
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score,mean_absolute_error
from sklearn.ensemble import RandomForestRegressor
from sklearn.datasets import load_digits,load_iris
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from scipy.stats import pearsonr
rng=np.random.default_rng(91)
sns.set_theme(style="whitegrid",context="notebook")
# %%
iris=load_iris(as_frame=True)
df=iris.data.copy()
df['segment']=iris.target_names[iris.target]
x,y='sepal length (cm)','petal length (cm)'
assert (df.iloc[:,:4]>0).all().all()
print('Repeated measurements',df.duplicated().sum())
# %%
# Exercise the quality rules on a deliberately corrupted copy.
def inspect_frame(frame):
    return int(frame.isna().sum().sum()), int(frame.index.duplicated().sum())
probe=pd.concat([df,df.iloc[:1]]).copy()
probe.iloc[-1,0]=np.nan
assert inspect_frame(probe)==(1,1)
clean=probe.dropna().astype(df.dtypes)
pd.testing.assert_frame_equal(clean,df)
print("Source shape, missing cells and duplicate keys",df.shape,inspect_frame(df))
print(df.dtypes.astype(str).value_counts())
print(df[[x,y]].describe().round(3))
print('Correlation',round(pearsonr(df[x],df[y]).statistic,4))
print('Above median',len(df.loc[df[y]>df[y].median()]))
# %%
# Preserve each source row. Compare grouped totals using two independent methods.
with sqlite3.connect(':memory:') as conn:
    df.to_sql('records',conn,index=True,index_label='row_id')
    sql=f'SELECT segment,count(*) AS n,avg("{y}") AS mean_value FROM records GROUP BY segment ORDER BY segment'
    report=pd.read_sql_query(sql,conn)
    assert conn.execute('select count(distinct row_id) from records').fetchone()[0]==len(df)
    print(sql)
assert report.n.sum()==len(df)
np.testing.assert_allclose(report.mean_value,df.groupby('segment')[y].mean())
print(report.round(3).to_string(index=False))
report.to_csv("groups.csv",index=False)
# %%
for name,g in df.groupby('segment'):
    print(name,'within-group r',round(pearsonr(g[x],g[y]).statistic,3))
a=df.loc[df.segment=='virginica',y].to_numpy()
b=df.loc[df.segment=='versicolor',y].to_numpy()
diff=lambda s:rng.choice(s,size=(5000,len(s)),replace=True).mean(axis=1)
print('Mean gap and percentile interval',a.mean()-b.mean(),np.quantile(diff(a)-diff(b),[.025,.975]))
train,test=train_test_split(df.index,stratify=df.segment,test_size=.3,random_state=91)
tree=DecisionTreeClassifier(max_depth=2,random_state=91).fit(df.loc[train,[x,y]],df.segment[train])
print('Test accuracy',tree.score(df.loc[test,[x,y]],df.segment[test]))
# %%
fig,ax=plt.subplots(2,2,figsize=(12,8),layout='constrained')
sns.histplot(data=df,x=y,bins=22,color='#147266',ax=ax[0,0])
sns.scatterplot(data=df,x=x,y=y,alpha=.55,s=24,color='#375891',ax=ax[0,1])
sns.barplot(data=report,x='segment',y='mean_value',color='#16796F',ax=ax[1,0])
sns.boxplot(data=df,x='segment',y=y,color='#b9dcd5',ax=ax[1,1])
ax[1,0].set_ylabel('Mean '+y)
for a in ax[1]:
    a.tick_params(axis='x',labelrotation=25,labelsize=9)
for a,t in zip(ax.flat,['Distribution','Paired observations','Segment average','Spread within groups']):
    a.set_title(t,loc='left',weight='bold')
fig.savefig('analysis.png',dpi=125)
plt.show()
