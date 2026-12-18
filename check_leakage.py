import pandas as pd
d=pd.read_csv('dataset_full.csv')
ok=True
a=d.groupby('author_id').split.nunique(); b=a[a>1]
print('authors in >1 split:',len(b)); ok&=len(b)==0
t=d.text.str.lower().str.strip().str.replace(r'\s+',' ',regex=True)
g=d.assign(t=t).groupby('t').split.nunique(); b=g[g>1]
print('texts in >1 split:',len(b)); ok&=len(b)==0
print('dup texts total:',t.duplicated().sum()); ok&=t.duplicated().sum()==0
tst=d[d.split=='test']
print('test size',len(tst),'kk',(tst.language=='kk').sum(),'per class',tst.label.value_counts().to_dict())
print('OK' if ok else 'PROBLEM')
