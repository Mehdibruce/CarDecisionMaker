"""Train chronological 1–3 year cohort-return models from two auction archives.
Usage: python train_v2.py auctions.json sothebys_scraped.csv --output collector-model-v2.json
Cars & Bids packed schema v6 or reduced JSONL [year,make,model,price,miles,body,trans,month].
RM Sotheby's: only explicitly sold USD vehicles at identified US auction locations and year.
No imputed mileage/trim for RM; separate source cohorts. No transaction rows exported.
"""
import argparse,json,re
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor,ExtraTreesRegressor,GradientBoostingRegressor,HistGradientBoostingRegressor
from sklearn.pipeline import make_pipeline

P=argparse.ArgumentParser()
P.add_argument('carsbids',type=Path);P.add_argument('sothebys',type=Path);P.add_argument('--output',type=Path,default=Path('collector-model-v2.json'))
args=P.parse_args()
if args.carsbids.suffix=='.jsonl':
    records=[json.loads(l) for l in args.carsbids.read_text().splitlines() if l.strip()]
else:
    d=json.loads(args.carsbids.read_text());assert d['meta']['schema_version']==6 and d['meta']['epoch']=='2021-08'
    records=[[r[0],d['makes'][r[1]],r[2],r[3],r[4],d['bodies'][r[9]],r[10],r[11]] for r in d['records'] if r[7]==1 and 2000<=r[3]<=300000 and 0<r[4]<300000 and 1980<=r[0]<=2026 and 0<=r[11]<60 and 0<=r[9]<len(d['bodies']) and r[10] in ('A','M')]
cb=pd.DataFrame(records,columns=['year','make','model','price','miles','body','trans','month']).drop_duplicates()
cb['end']=2022+cb.month//12;cb['source']='CB';cb['known_miles']=1
# RM historical archive: use event year, known US event geography and explicit dollar sale.
rm=pd.read_csv(args.sothebys).drop_duplicates()
raw_rm=len(rm)
us=r'AUBURN|FORT LAUDERDALE|CARLISLE|MICHIGAN|MONTEREY|ARIZONA|HERSHEY|AMELIA ISLAND|SANTA MONICA|CALIFORNIA'
rm=rm[rm.auction_location.str.contains(us,case=False,na=False)].copy()
rm['price']=pd.to_numeric(rm.price.str.extract(r'^Sold For \$([\d,]+)$')[0].str.replace(',',''),errors='coerce')
rm['year']=pd.to_numeric(rm.car_info.str.extract(r'^(\d{4})\b')[0],errors='coerce')
rm['end']=pd.to_numeric(rm.auction_location.str.extract(r'(20[01]\d)\s*$')[0],errors='coerce')
# Restrict to identifiable common passenger vehicle makes; exclude replicas/parts/custom builds.
makes='Aston Martin|Alfa Romeo|Mercedes-Benz|Rolls-Royce|Land Rover|Austin-Healey|De Tomaso|Chevrolet|Oldsmobile|Volkswagen|Plymouth|Pontiac|Porsche|Cadillac|Lincoln|Chrysler|Ferrari|Lamborghini|Maserati|Jaguar|Toyota|Nissan|Datsun|Lexus|Acura|Honda|Mazda|Subaru|Mitsubishi|Bentley|Lotus|Shelby|BMW|Audi|Volvo|Saab|Fiat|Ford|Dodge|Buick|Mercury|AMC|Packard|MG|GMC|Jeep'
parts=rm.car_info.str.extract(r'^\d{4}\s+('+makes+r')\s+([^\s,]+)',flags=re.I)
lookup={m.lower():m for m in makes.split('|')}
rm['make']=parts[0].str.lower().map(lookup);rm['model']=parts[1].str.strip('.,').str.upper()
rm=rm[rm.price.between(2000,300000)&rm.year.between(1960,2019)&rm.end.notna()&(rm.year<=rm.end+1)&rm.make.notna()&rm.model.notna()&~rm.car_info.str.contains(r'replica|restomod|resto-mod|tribute|clone|custom|pro street|hot rod|rat rod|motorcycle|chassis only|engine only|parts car',case=False,na=False)].copy()
# Unknown trim, transmission and mileage stay unknown; body extracted only from explicit words.
rm['body']='Unknown'
for pattern,label in [(r'\b(convertible|cabriolet|roadster|spider)\b','Convertible'),(r'\bcoupe\b','Coupe'),(r'\bsedan\b','Sedan'),(r'\b(wagon|estate)\b','Wagon'),(r'\b(pickup|truck)\b','Truck')]:
    rm.loc[rm.car_info.str.contains(pattern,case=False,na=False),'body']=label
rm['trans']='Unknown';rm['miles']=np.nan;rm['known_miles']=0;rm['source']='RM'
# Source specific families: basic RM name token never merged with richer CB model family.
data=pd.concat([cb,rm],ignore_index=True)
data['year']=data.year.astype(int);data['end']=data.end.astype(int)
data['family']=data.make+' / '+data.model
keys=['source','make','family','year','body','trans','end']
agg=data.groupby(keys,as_index=False).agg(price=('price','median'),miles=('miles','median'),n=('price','size'))
agg=agg[agg.n>=2]
pairs=[]
for h in (1,2,3):
    a=agg.copy();b=agg.copy();b['end']-=h
    q=a.merge(b,on=keys,suffixes=('_0','_1'));q['horizon']=h;q['target_end']=q.end+h
    q['age']=(q.end-q.year).clip(lower=0)
    q['log_age']=np.log1p(q.age)
    q['has_miles']=q.miles_0.notna().astype(int)
    q['log_miles']=np.log1p(q.miles_0.fillna(0)/10000)
    q['delta_miles']=np.log1p(q.miles_1.fillna(0)/10000)-q.log_miles
    q['log_price']=np.log(q.price_0)
    q['target']=np.log(q.price_1/q.price_0)
    # No future sales count or future price as features; endpoint mileage is scenario input.
    pairs.append(q)
pairs=pd.concat(pairs,ignore_index=True)
nums=['log_age','log_miles','delta_miles','log_price','horizon','has_miles']
cats=['source','make','family','body','trans']
features=nums+cats
def pipeline(model):
    return make_pipeline(ColumnTransformer([('n',StandardScaler(),nums),('c',OneHotEncoder(handle_unknown='ignore',sparse_output=False),cats)],sparse_threshold=0),model)
def result(q,p):
    actual=np.expm1(q.target.to_numpy())*100; pred=np.expm1(p)*100
    return {'n':int(len(q)),'mae':float(np.mean(np.abs(actual-pred))),'median_ae':float(np.median(np.abs(actual-pred))),'direction':float(np.mean((pred>0)==(actual>0)))}
def by_h(q,p):
    return {str(h):result(q[q.horizon==h],p[q.horizon.to_numpy()==h]) for h in (1,2,3) if (q.horizon==h).any()}
specs=[
 ('Ridge (α=5)',lambda:Ridge(alpha=5)),
 ('Ridge (α=50)',lambda:Ridge(alpha=50)),
 ('Random forest',lambda:RandomForestRegressor(n_estimators=100,max_depth=8,min_samples_leaf=8,max_features=.65,n_jobs=4,random_state=42)),
 ('Extra trees',lambda:ExtraTreesRegressor(n_estimators=100,max_depth=8,min_samples_leaf=8,max_features=.8,n_jobs=4,random_state=42)),
 ('Gradient boosting',lambda:GradientBoostingRegressor(n_estimators=120,max_depth=3,learning_rate=.04,min_samples_leaf=10,loss='huber',random_state=42)),
 ('Histogram gradient boosting',lambda:HistGradientBoostingRegressor(max_iter=120,max_leaf_nodes=15,min_samples_leaf=15,learning_rate=.06,l2_regularization=2,random_state=42))
]
# Candidates are selected ONLY on 2025 endpoint, final test ends July 2026.
train=pairs[pairs.target_end<=2024];val=pairs[(pairs.target_end==2025)&(pairs.source=='CB')];test=pairs[(pairs.target_end==2026)&(pairs.source=='CB')]
scores=[];fits={}
for source_set in ['combined','CB only']:
    subset=train if source_set=='combined' else train[train.source=='CB']
    for name,fn in specs:
        model=pipeline(fn()).fit(subset[features],subset.target)
        pred=model.predict(val[features]);metric=result(val,pred)
        key=(source_set,name);fits[key]=fn
        scores.append({'data':source_set,'model':name,'training_n':len(subset),'validation':metric,'validation_by_h':by_h(val,pred)})
        print(source_set,name,round(metric['mae'],3),flush=True)
# No-change is a benchmark rather than a model eligible for automatic deployment.
best=min(scores,key=lambda row:row['validation']['mae']);source_set=best['data'];name=best['model'];fn=fits[source_set,name]
# Refit on training + validation before untouched test. Every candidate also tested for transparency; winner is NOT re-selected using test.
for row in scores:
    data_mode=row['data'];mfn=fits[data_mode,row['model']]
    sub=pairs[pairs.target_end<=2025];sub=sub if data_mode=='combined' else sub[sub.source=='CB']
    mod=pipeline(mfn()).fit(sub[features],sub.target);pp=mod.predict(test[features])
    row['test']=result(test,pp);row['test_by_h']=by_h(test,pp)
best_train=pairs[pairs.target_end<=2025];best_train=best_train if source_set=='combined' else best_train[best_train.source=='CB']
hold=pipeline(fn()).fit(best_train[features],best_train.target)
pp=hold.predict(test[features])
residual=test.target.to_numpy()-pp
intervals={str(h):[float(v) for v in np.quantile(residual[test.horizon.to_numpy()==h],[.1,.9])] for h in (1,2,3)}
zero=result(test,np.zeros(len(test)))
# Refit winner with all observations for current forecasts; no evaluation on the refitted data.
full=pairs if source_set=='combined' else pairs[pairs.source=='CB']
prod=pipeline(fn()).fit(full[features],full.target)
pre,reg=prod
scaler=pre.named_transformers_['n'];enc=pre.named_transformers_['c']
# Export portable sklearn model using Python-generated grid for exact same inference in browser.
# Coefs or decision trees encoded feature index/threshold/children/prediction. HistGB nodes use raw values.
meta={'numeric':nums,'mean':scaler.mean_.tolist(),'scale':scaler.scale_.tolist(),'categorical':cats,'levels':[v.tolist() for v in enc.categories_]}
def tree(t):
    return [[int(f),float(z),int(l),int(r),float(v)] for f,z,l,r,v in zip(t.feature,t.threshold,t.children_left,t.children_right,t.value[:,0,0])]
if isinstance(reg,Ridge):
    meta.update(kind='linear',coef=reg.coef_.tolist(),intercept=float(reg.intercept_))
elif isinstance(reg,(RandomForestRegressor,ExtraTreesRegressor)):
    meta.update(kind='forest',trees=[tree(t.tree_) for t in reg.estimators_])
elif isinstance(reg,GradientBoostingRegressor):
    meta.update(kind='boost',base=float(reg.init_.constant_[0,0]),rate=reg.learning_rate,trees=[tree(t.tree_) for t in reg.estimators_.ravel()])
elif isinstance(reg,HistGradientBoostingRegressor):
    meta.update(kind='hist',base=float(reg._baseline_prediction.ravel()[0]),trees=[[[int(n['feature_idx']),float(n['num_threshold']),int(n['left']),int(n['right']),float(n['value']),bool(n['is_leaf'])] for n in stage[0].nodes] for stage in reg._predictors])
else: raise TypeError(type(reg))
# export only derived model parameters, not underlying transactions.
out={'source_counts':{'CB':len(cb),'RM':len(rm),'RM_raw':raw_rm},
     'source_dates':{'CB':'Aug 2021–Jul 2026','RM':f'{rm.end.min()}–{rm.end.max()}'},
     'pairs':len(pairs),'pair_counts':{str(k):int(v) for k,v in pairs.groupby('source').size().items()},
     'train_n':len(train),'validation_n':len(val),'test_n':len(test),'test_baseline':zero,
     'baseline_by_h':by_h(test,np.zeros(len(test))),'validation_baseline':result(val,np.zeros(len(val))),
     'selected':{'model':name,'data':source_set},'results':scores,'residual_quantiles':intervals,
     'family_counts':{fam:{str(h):int(((full.family==fam)&(full.horizon==h)&(full.source=='CB')).sum()) for h in (1,2,3)} for fam in ['Lexus / LC 500','Lexus / IS','Porsche / 718 Cayman','Chevrolet / C8 Corvette']},
     'family_auto_counts':{fam:{str(h):int(((full.family==fam)&(full.horizon==h)&(full.source=='CB')&(full.body==body)&(full.trans=='A')).sum()) for h in (1,2,3)} for fam,body in [('Lexus / LC 500','Coupe'),('Lexus / IS','Sedan'),('Porsche / 718 Cayman','Coupe'),('Chevrolet / C8 Corvette','Coupe')]},
     'fit_n':len(full),'model':meta,'source_refs':{'CB':'bc5a81a750df20bc2ff7adb97bdfaa7ec1c2d5d1','RM':'53da40e0ae77a8fd1945323bcb2bc3de9c734114'}}
# Prediction fixtures: validate JS against Python exact model before applying.
fixtures=pd.DataFrame([{'log_age':np.log1p(age),'log_miles':np.log1p(m/10000),'delta_miles':np.log1p((m+15000*h)/10000)-np.log1p(m/10000),'log_price':np.log(price),'horizon':h,'has_miles':1,'source':'CB','make':'Lexus','family':family,'body':body,'trans':'A'} for age,m,price,family,body in [(8,30000,82000,'Lexus / LC 500','Coupe'),(4,30000,62000,'Lexus / IS','Sedan'),(1,30000,48000,'Lexus / IS','Sedan')] for h in (1,2,3)])
out['fixtures']=[{'features':d,'prediction':float(y)} for d,y in zip(fixtures.to_dict('records'),prod.predict(fixtures[features]))]
args.output.write_text(json.dumps(out,separators=(',',':')))
print(json.dumps({k:v for k,v in out.items() if k not in ('model','fixtures','results')},indent=2),flush=True)
print('Selected test',best['test'], 'by horizon',best['test_by_h'],flush=True)
