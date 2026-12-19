"""Engine-aware auction return models. Input: master CSV from MattSnively/CarsAndBidsData,
or compact JSONL files [year,make,family,price,miles,body,trans,date,engine,title,url,title_status].
No model-year production estimates sourced after forecast origin. Auction frequency is NOT production.
Nonoverlapping Sep-Feb and Mar-Aug windows; 2025/2026 chronological holdout.
"""
import argparse, glob, json, math, re
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import Ridge
from sklearn.ensemble import ExtraTreesRegressor,RandomForestRegressor,GradientBoostingRegressor
p=argparse.ArgumentParser();p.add_argument('input');p.add_argument('--output',default='collector-model-v3.json');a=p.parse_args()
cols=['year','make','family','price','miles','body','trans','date','engine','title','url','title_status']
if a.input.endswith('.csv'):
 d=pd.read_csv(a.input,low_memory=False);d=d[d.sold.astype(str).str.lower().eq('true')&d.auction_status.eq('sold')]
 d=d.rename(columns={'model':'family','sale_price':'price','mileage':'miles','body_style':'body','transmission':'trans','end_date':'date','full_title':'title'})[cols]
else:
 d=pd.DataFrame([json.loads(l) for f in glob.glob(a.input) for l in Path(f).read_text().splitlines() if l],columns=cols)
d=d.drop_duplicates('url');d.date=pd.to_datetime(d.date,errors='coerce')
d=d[d.year.between(1980,2026)&d.price.between(2000,300000)&d.miles.between(1,299999)&d.date.between('2021-09-01','2026-02-28')&d.body.notna()&d.body.ne('')&d.make.notna()&d.family.notna()]
# No known salvage/rebuilt, and require reported clean title. Title is not a condition guarantee.
d=d[d.title_status.fillna('').str.startswith('Clean')].copy()
d['trans']=d.trans.str.extract(r'^(Automatic|Manual)')[0].map({'Automatic':'A','Manual':'M'});d=d[d.trans.notna()]
d['family']=d.make+' / '+d.family
def eng(x):
 x=str(x);m=re.search(r'(\d+(?:\.\d+)?)\s*L\b',x,re.I);l=float(m[1]) if m else 0
 c=re.search(r'\b(V|I|Inline[- ]?|Flat[- ]?|W)\s*(\d+)\b',x,re.I)
 layout=(c[1].lower().rstrip('- ') if c else 'unknown');layout={'i':'inline'}.get(layout,layout);cyl=int(c[2]) if c else 0
 asp='turbo' if 'turbo' in x.lower() else 'supercharged' if 'supercharg' in x.lower() else 'electric' if 'electric' in x.lower() else 'not specified' if not c else 'no forced induction listed'
 return l,cyl,layout,asp
def trim(f,t):
 t=str(t).upper()
 # Only recognisable performance/edition badges; no invented exact trims for other models.
 if f=='Lexus / IS':
  m=re.search(r'\bIS\s*([2345]\d\d|F)\b',t);return 'IS '+m[1] if m else 'unclassified'
 if f=='Lexus / LC 500':return 'LC 500h' if re.search(r'LC\s*500H',t) else 'LC 500' if 'LC 500' in t else 'unclassified'
 if f=='Porsche / 718 Cayman':
  for pat,label in [(r'GT4\s*RS','GT4 RS'),(r'\bGT4\b','GT4'),(r'GTS\s*4\.0','GTS 4.0'),(r'\bGTS\b','GTS'),(r'CAYMAN\s+S\b','S'),(r'CAYMAN\s+T\b','T')]:
   if re.search(pat,t):return label
  return 'base'
 if f=='Chevrolet / C8 Corvette':
  for pat,label in [(r'\bZR1\b','ZR1'),(r'\bZ06\b','Z06'),(r'E[- ]RAY','E-Ray'),(r'STINGRAY','Stingray')]:
   if re.search(pat,t):return label
  return 'unclassified'
 # Keep general badges separate; engine already distinguishes much of the lineup.
 for pat,label in [(r'\b(?:GT3 RS|GT2 RS|GT4 RS|SVJ|CSL|ZL1|ZR1)\b','extreme'),(r'\b(?:GT3|GT4|Z06|GTS|TYPE R|STI|NISMO|SHELBY|BLACK SERIES|COMPETITION)\b','performance'),(r'\b(?:LIMITED EDITION|LAUNCH EDITION|ANNIVERSARY EDITION|FINAL EDITION)\b','edition')]:
  if re.search(pat,t):return label
 return 'unclassified'
d[['liters','cylinders','layout','aspiration']]=pd.DataFrame(d.engine.map(eng).tolist(),index=d.index)
d=d[(d.cylinders>0)&(d.liters>0)].copy() # train on combustion cars with explicit engine
d['trim']=[trim(f,t) for f,t in zip(d.family,d.title)]
d['edition']=d.title.fillna('').str.contains(r'\b(?:edition|anniversary|inspiration series|championship)\b',case=False,regex=True).astype(int)
# Period 0: Sep 2021-Feb 2022. Periods disjoint, no overlap between train/val/test targets.
d['period']=(d.date.dt.year-2021)*2+(d.date.dt.month>=3).astype(int)+(d.date.dt.month>=9).astype(int)-2
# Correct Jan/Feb 2022 = 0; Mar-Aug=1; Sep-Dec=2
assert d.period.min()==0 and d.period.max()==8
sig=['family','liters','cylinders','layout','aspiration','trim','edition'];basekeys=['make','family','year','body','trans'];keys=basekeys+sig[1:]
agg=d.groupby(keys+['period'],as_index=False).agg(price=('price','median'),miles=('miles','median'),n=('price','size'))
agg=agg[agg.n>=2]
def history(period):
 recent=d[d.period.between(period-1,period)]
 sc=recent.groupby(sig).size().rename('count').reset_index()
 fc=recent.groupby('family').size().rename('family_count').reset_index()
 latest=d[d.period<=period].groupby('family').year.max().rename('latest_year').reset_index()
 return sc.merge(fc,on='family').merge(latest,on='family')
def year_end(period):return 2022+period//2
pairs=[]
for h in (1,2,3):
 b=agg.copy();b.period-=2*h
 q=agg.merge(b,on=keys+['period'],suffixes=('_0','_1'))
 q['horizon']=h;q['target_period']=q.period+2*h
 q=pd.concat([g.merge(history(int(t)),on=sig,how='left') for t,g in q.groupby('period')],ignore_index=True)
 q['log_age']=np.log1p((q.period.map(year_end)-q.year).clip(lower=0));q['log_miles']=np.log1p(q.miles_0/10000);q['delta_miles']=np.log1p(q.miles_1/10000)-q.log_miles;q['log_price']=np.log(q.price_0)
 q['log_count']=np.log1p(q['count']);q['auction_share']=q['count']/q.family_count;q['latest_gap']=(q.period.map(year_end)-q.latest_year).clip(lower=0);q['target']=np.log(q.price_1/q.price_0)
 pairs.append(q)
q=pd.concat(pairs,ignore_index=True)
base_n=['log_age','log_miles','delta_miles','log_price','horizon'];base_c=['make','family','body','trans']
feature_sets={'family only':(base_n,base_c),'engine + trim':(base_n+['liters','cylinders','edition'],base_c+['layout','aspiration','trim']),'engine + trim + supply proxies':(base_n+['liters','cylinders','edition','log_count','auction_share','latest_gap'],base_c+['layout','aspiration','trim'])}
train=q[q.target_period<=4];val=q[q.target_period.between(5,6)];test=q[q.target_period.between(7,8)]
print('sales',len(d),'pairs',len(q),'train/val/test',len(train),len(val),len(test),flush=True)
specs={'Ridge α=5':lambda:Ridge(alpha=5),'Ridge α=25':lambda:Ridge(alpha=25),'Random forest':lambda:RandomForestRegressor(n_estimators=100,max_depth=7,min_samples_leaf=5,max_features=.7,random_state=42,n_jobs=3),'Extra trees':lambda:ExtraTreesRegressor(n_estimators=100,max_depth=7,min_samples_leaf=5,max_features=.8,random_state=42,n_jobs=3),'Gradient boosting':lambda:GradientBoostingRegressor(n_estimators=90,max_depth=2,learning_rate=.04,min_samples_leaf=8,loss='huber',random_state=42)}
def fit(data,fs,model):
 n,c=feature_sets[fs]
 return make_pipeline(ColumnTransformer([('n',StandardScaler(),n),('c',OneHotEncoder(handle_unknown='ignore',sparse_output=False),c)],sparse_threshold=0),specs[model]()).fit(data,data.target)
def metrics(data,pred):
 y=np.expm1(data.target.to_numpy())*100;p=np.expm1(pred)*100
 return {'n':len(data),'mae':float(np.mean(np.abs(y-p))),'direction':float(np.mean((y>0)==(p>0)))}
res=[]
for fs in feature_sets:
 for mod in specs:
  model=fit(train,fs,mod);r={'features':fs,'model':mod,'validation':metrics(val,model.predict(val))};res.append(r);print(fs,mod,round(r['validation']['mae'],2),flush=True)
winner=min(res,key=lambda r:r['validation']['mae']);rich=min([r for r in res if r['features']!='family only'],key=lambda r:r['validation']['mae']);family=min([r for r in res if r['features']=='family only'],key=lambda r:r['validation']['mae'])
for r in res:
 mod=fit(q[q.target_period<=6],r['features'],r['model']);r['test']=metrics(test,mod.predict(test))
# Keep enriched and baseline separate if extra features fail to win.
def export(r):
 fs,mod=r['features'],r['model'];n,c=feature_sets[fs];hold=fit(q[q.target_period<=6],fs,mod);e=test.target.to_numpy()-hold.predict(test)
 intervals={str(h):np.quantile(e[test.horizon.to_numpy()==h],[.1,.9]).tolist() for h in (1,2,3)}
 prod=fit(q,fs,mod);pre,reg=prod;sc=pre.named_transformers_['n'];enc=pre.named_transformers_['c']
 m={'numeric':n,'mean':sc.mean_.tolist(),'scale':sc.scale_.tolist(),'categorical':c,'levels':[x.tolist() for x in enc.categories_]}
 def tree(t):return [[int(f),float(z),int(l),int(r),float(v)] for f,z,l,r,v in zip(t.feature,t.threshold,t.children_left,t.children_right,t.value[:,0,0])]
 if isinstance(reg,Ridge):m.update(kind='linear',coef=reg.coef_.tolist(),intercept=float(reg.intercept_))
 elif isinstance(reg,GradientBoostingRegressor):m.update(kind='boost',base=float(reg.init_.constant_[0,0]),rate=reg.learning_rate,trees=[tree(t.tree_) for t in reg.estimators_.ravel()])
 else:m.update(kind='forest',trees=[tree(t.tree_) for t in reg.estimators_])
 return {'selection':r,'model':m,'residual_quantiles':intervals},prod
profiles=[('2019 Lexus LC 500','Lexus / LC 500','5.0L V8','LC 500','Coupe',2019,82000),('2023 Lexus IS 500','Lexus / IS','5.0L V8','IS 500','Sedan',2023,62000),('2026 Lexus IS 350 F Sport','Lexus / IS','3.5L V6','IS 350','Sedan',2026,48000),('2022 Porsche 718 Cayman S','Porsche / 718 Cayman','2.5L Turbocharged Flat-4','S','Coupe',2022,77000),('2022 Chevrolet Corvette C8','Chevrolet / C8 Corvette','6.2L V8','Stingray','Coupe',2022,60000),('2024 BMW 840i GC','BMW / 8 Series','3.0L Turbocharged I6','unclassified','Sedan',2024,55000)]
profiles_out={};fixtures=[]
for name,f,engname,tr,b,y,price in profiles:
 l,cy,la,asp=eng(engname);fil=(d.family==f)&(d.liters==l)&(d.cylinders==cy)&(d.layout==la)&(d.aspiration==asp)&(d.trim==tr)&(d.edition==0)
 recent=d[d.period.between(7,8)];count=int((fil&d.period.between(7,8)).sum());fc=int((recent.family==f).sum());latest=int(d[d.family==f].year.max())
 matched=q[(q.family==f)&(q.liters==l)&(q.cylinders==cy)&(q.trim==tr)&(q.aspiration==asp)&(q.edition==0)]
 x={'liters':l,'cylinders':cy,'layout':la,'aspiration':asp,'trim':tr,'edition':0,'log_count':math.log1p(count),'auction_share':count/fc if fc else 0,'latest_gap':max(0,2026-latest)}
 profiles_out[name]={'features':x,'sales':int(fil.sum()),'recent_sales':count,'family_recent':fc,'latest_year':latest,'pairs':{str(h):int((matched.horizon==h).sum()) for h in (1,2,3)},'same_year_sales':int((fil&(d.year==y)&(d.body==b)&(d.trans=='A')).sum())}
 for h in (1,2,3):fixtures.append((name,{**x,'log_age':math.log1p(2027-y),'log_miles':math.log1p(3),'delta_miles':math.log1p((30000+15000*h)/10000)-math.log1p(3),'log_price':math.log(price),'horizon':h,'make':f.split(' / ')[0],'family':f,'body':b,'trans':'A'}))
rich_meta,richfit=export(rich);family_meta,famfit=export(family)
for meta,model in [(rich_meta,richfit),(family_meta,famfit)]:meta['fixtures']=[{'name':name,'features':x,'prediction':float(v)} for (name,x),v in zip(fixtures,model.predict(pd.DataFrame([x for _,x in fixtures])))]
out={'sales':len(d),'pairs':len(q),'train':len(train),'validation':len(val),'test':len(test),'horizon_counts':{stage:{str(h):int((data.horizon==h).sum()) for h in (1,2,3)} for stage,data in [('train',train),('validation',val),('test',test)]},'results':res,'selected':winner,'rich':rich_meta,'family':family_meta,'profiles':profiles_out,'baseline':metrics(test,np.zeros(len(test))),'source_blob':'074050da465635f489f4a51b9b4a73b1fb304d4e'}
Path(a.output).write_text(json.dumps(out,separators=(',',':')))
print(json.dumps({k:v for k,v in out.items() if k not in ['rich','family','results']},indent=2),flush=True)
