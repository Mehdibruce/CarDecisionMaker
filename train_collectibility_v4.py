"""V4 market-history and dated production/discontinuation auction return models. Input: master CSV from MattSnively/CarsAndBidsData,
or compact JSONL files [year,make,family,price,miles,body,trans,date,engine,title,url,title_status].
No model-year production estimates sourced after forecast origin. Auction frequency is NOT production.
Nonoverlapping Sep-Feb and Mar-Aug windows; 2025/2026 chronological holdout.
"""
import argparse, glob, json, math, re
from functools import lru_cache
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import Ridge
from sklearn.ensemble import ExtraTreesRegressor,RandomForestRegressor,GradientBoostingRegressor
p=argparse.ArgumentParser();p.add_argument('input');p.add_argument('--output',default='collector-model-v4.json');a=p.parse_args()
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

# All figures are dated publications, not data inferred from future listings.
# Scope: Porsche combined nameplate calendar-year WORLD production; Corvette C8 model-year all variants.
# Toyota/Lexus annual US SALES, not production. Unknown values stay explicitly flagged.
production=[];retail=[];events=[]
P1='https://pnr-prd2-pub1.newsroom.porsche.com/en/company/annual-sustainability-report-2021/brief-overview.html'
P2='https://newsroom.porsche.com/en/company/facts-and-figures.html'
P3='https://newsroom.porsche.com/en/company/annual-sustainability-report-2023/key-financials.html'
P4='https://newsroom.porsche.com/files/Geschaefts-und_Nachhaltigkeitsbericht_2024_Porsche_AG_%28Konzernabschluss_IFRS%29.pdf'
for yr,date,vals,src in [(2019,'2022-03-18',[37585,19263,89744,95293,31192,1386],P1),(2020,'2022-03-18',[28672,22655,78490,82137,21832,29468],P1),(2021,'2022-03-18',[38790,18477,84857,86233,33250,38474],P1),(2022,'2023-06-20',[41947,18080,91117,98113,35241,36823],P2),(2023,'2024-03-12',[55655,23605,87334,96600,33689,39397],P3),(2024,'2025-04-01',[49095,23790,84330,93864,30369,21302],P4)]:
 for line,n in zip(['Porsche / 911 line','Porsche / 718 line','Porsche / Macan','Porsche / Cayenne','Porsche / Panamera','Porsche / Taycan'],vals):production.append([line,yr,date,n,'world calendar-year model line',src])
for yr,date,n,src in [(2020,'2020-11-23',20368,'https://www.corvetteblogger.com/2020/11/23/final-production-statistics-for-the-2020-corvette-model-year/'),(2021,'2021-09-15',26216,'https://www.corvetteblogger.com/2021/09/15/final-production-statistics-for-the-2021-corvette-model-year/'),(2022,'2022-08-01',25831,'https://www.corvetteactioncenter.com/wp-content/uploads/2022/07/2022-corvette-production-numbers.pdf'),(2023,'2024-02-01',53785,'https://www.corvettemuseum.org/wp-content/uploads/2024/01/ProductionYearEndStats_WithWatermark.pdf'),(2025,'2025-10-15',25835,'https://www.corvettemuseum.org/2025-corvette-model-year-end-stats/')]:
 production.append(['Chevrolet / C8 Corvette',yr,date,n,'world model-year generation, all variants',src])
for yr,date,vals,src in [(2020,'2022-02-01',[13600,3808,43292,2560,3617,1325], 'https://pressroom.lexus.com/?generate_pdf=63682'),(2021,'2022-02-01',[21998,2987,45406,76,3739,2782],'https://pressroom.lexus.com/?generate_pdf=63682'),(2023,'2025-02-01',[22521,1752,39117,None,2234,1761],'https://www.autoevolution.com/pdf/news_attachements/most-toyota-gr-supras-delivered-in-the-us-in-2024-were-manuals-245043.pdf'),(2024,'2025-02-01',[18946,1854,43156,None,2163,1464],'https://www.autoevolution.com/pdf/news_attachements/most-toyota-gr-supras-delivered-in-the-us-in-2024-were-manuals-245043.pdf')]:
 for family,n in zip(['IS','RC','ES','GS','LS','LC 500'],vals):
  if n is not None:retail.append(['Lexus / '+family,yr,date,n,'US calendar-year nameplate sales',src])
# BMW official US annual nameplate sales; not 840i production.
for yr,n in [(2024,5345),(2025,4029)]:
 retail.append(['BMW / 8 Series',yr,'2026-01-05',n,'US calendar-year nameplate sales, all variants','https://www.press.bmwgroup.com/usa/article/attachment/T0454803EN_US/642131'])
# Event type and source date; restrict trims/generations where needed. Event unknown is not proof of continued production.
events=[
 ['BMW / 8 Series',2018,2026,'*','2025-12-18','2026-04-30','model','https://www.bmwblog.com/2025/12/18/bmw-8-series-production-ends/','',''],
 ['Honda / S2000',1999,2009,'*','2009-01-27','2009-06-30','model','https://global.honda/en/newsroom/news/2009/4090127eng.html','',''],
 ['Mazda / RX-8',2003,2012,'*','2011-10-07','2012-06-30','model','https://newsroom.mazda.com/en/publicity/release/2011/201110/111007a.html','',''],
 ['Mitsubishi / Lancer Evolution',1992,2015,'*','2015-04-17','2015-12-31','model','https://www.motortrend.com/news/mitsubishi-reveals-japan-only-lancer-evolution-x-final-edition','',''],
 ['Dodge / Viper',1992,2017,'*','2016-06-21','2017-12-31','model','https://www.prnewswire.com/news-releases/dodge-celebrates-25th-anniversary-and-final-year-of-viper-production-with-five-exclusive-limited-edition-models-300287821.html','',''],
 ['Lotus / Elise',1996,2021,'*','2021-12-22','2021-12-22','model','https://lulop.com/en_EN/post/show/230252/production-ends-for-lotus-elis.html','https://lulop.com/en_EN/post/show/230252/production-ends-for-lotus-elis.html','2021-12-22'],
 ['Lotus / Exige',2000,2021,'*','2021-12-22','2021-12-22','model','https://lulop.com/en_EN/post/show/230252/production-ends-for-lotus-elis.html','https://lulop.com/en_EN/post/show/230252/production-ends-for-lotus-elis.html','2021-12-22'],
 ['Lotus / Evora',2009,2021,'*','2021-12-22','2021-12-22','model','https://lulop.com/en_EN/post/show/230252/production-ends-for-lotus-elis.html','https://lulop.com/en_EN/post/show/230252/production-ends-for-lotus-elis.html','2021-12-22'],
 ['Acura / NSX',2016,2022,'*','2021-08-12','2022-11-16','model','https://acuranews.com/en-US/releases/2022-acura-nsx-revealed-at-monterey-car-week','https://acuranews.com/en-US/releases/acura-completes-production-of-final-nsx-type-s-begins-hand-assembly-of-limited-run-tlx-type-s-pmc-edition','2022-11-16'],
 ['BMW / i8',2013,2020,'*','2020-06-25','2020-06-25','model','https://www.press.bmwgroup.com/global/article/detail/T0309945EN/final-18-bmw-i8-cars-leave-plant-leipzig','https://www.press.bmwgroup.com/global/article/detail/T0309945EN/final-18-bmw-i8-cars-leave-plant-leipzig','2020-06-25'],
 ['Dodge / Challenger',2008,2023,'*','2023-07-17','2023-12-31','generation','https://blog.stellantisnorthamerica.com/2023/07/17/last-call-for-dodge-last-call-drive-begins-for-final-orders-of-hemi-powered-2023-dodge-challenger-and-charger-muscle-cars/','',''],
 ['Dodge / Charger',2006,2023,'*','2023-07-17','2023-12-31','generation','https://blog.stellantisnorthamerica.com/2023/07/17/last-call-for-dodge-last-call-drive-begins-for-final-orders-of-hemi-powered-2023-dodge-challenger-and-charger-muscle-cars/','',''],
 ['Audi / R8',2007,2024,'*','2024-11-15','2024-03-31','model','https://www.audi.com/en/media-releases/the-audi-r8-a-captivating-legend-16374','https://www.audi.com/en/media-releases/the-audi-r8-a-captivating-legend-16374','2024-11-15'],
 ['Audi / TT',1998,2023,'*','2024-11-15','2023-11-30','model','https://www.audi.com/en/media-releases/the-audi-tt-an-icon-of-brand-history-16375','https://www.audi.com/en/media-releases/the-audi-tt-an-icon-of-brand-history-16375','2024-11-15'],
 ['Porsche / 718 Cayman',2017,2025,'*','2025-05-22','2025-10-31','model','https://www.caranddriver.com/news/a61534170/porsche-718-internal-combustion-dead-for-2025/','https://newsroom.porsche.com/en_US/2026/company/porsche-reports-us-retail-sales-for-half-year-2026.html','2026-07-15'],
 ['Porsche / 718 Boxster',2017,2025,'*','2025-05-22','2025-10-31','model','https://www.caranddriver.com/news/a61534170/porsche-718-internal-combustion-dead-for-2025/','https://newsroom.porsche.com/en_US/2026/company/porsche-reports-us-retail-sales-for-half-year-2026.html','2026-07-15'],
 ['Lexus / LC 500',2018,2026,'LC 500','2026-01-30','2026-08-31','model','https://www.roadandtrack.com/news/a70202730/lexus-lc-500-production-ends-august-2026/','',''],
 ['Lexus / IS',2022,2025,'IS 500','2025-09-09','2025-12-31','trim','https://pressroom.lexus.com/2026-lexus-is-perfecting-the-sport-sedan/','',''],
 ['Chevrolet / C8 Corvette',2020,2026,'Stingray','2026-06-05','2026-12-31','engine','https://news.chevrolet.com/newsroom.detail.html/Pages/topic/us/en/2026/jun/0605-chevrolet-corvette-engines.html','','']
]
def line_for(f):
 if f.startswith('Porsche / ') and '911' in f:return 'Porsche / 911 line'
 if f in ('Porsche / 718 Cayman','Porsche / 718 Boxster'):return 'Porsche / 718 line'
 return f
@lru_cache(None)
def metadata(f,y,tr,date):
 line=line_for(f);pr=sorted([r for r in production if r[0]==line and r[2]<=date],key=lambda r:r[1]);us=sorted([r for r in retail if r[0]==f and r[2]<=date],key=lambda r:r[1])
 matched=[r for r in pr if r[1]==y];latest=pr[-1] if pr else None;exact=matched[-1] if matched else None;rs=us[-1] if us else None
 ev=[r for r in events if r[0]==f and r[1]<=y<=r[2] and (r[3]==tr or r[3]=='*') and r[4]<=date]
 e=ev[-1] if ev else None
 ended=bool(e and e[9] and e[9]<=date and e[5]<=date)
 v={'known_production':int(latest is not None),'log_production':math.log1p(latest[3]) if latest else 0,'known_vintage_production':int(exact is not None),'log_vintage_production':math.log1p(exact[3]) if exact else 0,'known_us_sales':int(rs is not None),'log_us_sales':math.log1p(rs[3]) if rs else 0,'discontinuation_announced':int(bool(e)),'engine_change_announced':int(bool(e and e[6]=='engine')),'confirmed_ended':int(ended),'planned_end_passed':int(bool(e and e[5]<=date)),'years_since_announcement':max(0,(pd.Timestamp(date)-pd.Timestamp(e[4])).days/365.25) if e else 0}
 return v,{'latest_production':latest,'vintage_production':exact,'retail_sales':rs,'event':e}
def origin_date(t):
 return f'{2022+t//2}-{ "02-28" if t%2==0 else "08-31"}'
# Compare fixed make/family/model-year/body/transmission cohorts across previous semiannual periods.
# Match only periods available as of origin. Family momentum pools matched changes (not unmatched market medians).
broad=d.groupby(basekeys+['period'],as_index=False).agg(p=('price','median'),n=('price','size'))
broad=broad[broad.n>=2]
prior=broad.copy();prior.period+=1
past=broad.merge(prior,on=basekeys+['period'],suffixes=('_now','_prev'));past['momentum']=np.log(past.p_now/past.p_prev)
family_momentum=past.groupby(['family','period']).momentum.agg(['median','size']).to_dict('index')
market_momentum=past.groupby('period').momentum.median().to_dict()
own_momentum=past.set_index(basekeys+['period']).momentum.to_dict()
def history_features(f,make,y,b,t,period):
 own=own_momentum.get((make,f,y,b,t,period));fam=family_momentum.get((f,period))
 return {'own_momentum':float(own or 0),'own_momentum_known':int(own is not None),'family_momentum':float(fam['median']) if fam else 0,'family_momentum_known':int(fam is not None),'market_momentum':float(market_momentum.get(period,0))}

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
extra_rows=[]
for r in q.itertuples():
 meta,_=metadata(r.family,int(r.year),r.trim,origin_date(int(r.period)))
 extra_rows.append({**meta,**history_features(r.family,r.make,int(r.year),r.body,r.trans,int(r.period))})
q=pd.concat([q,pd.DataFrame(extra_rows)],axis=1)
base_n=['log_age','log_miles','delta_miles','log_price','horizon'];base_c=['make','family','body','trans']
engine_n=base_n+['liters','cylinders','edition'];engine_c=base_c+['layout','aspiration','trim']
history_n=['log_count','auction_share','latest_gap','own_momentum','own_momentum_known','family_momentum','family_momentum_known','market_momentum']
meta_n=['known_production','log_production','known_vintage_production','log_vintage_production','known_us_sales','log_us_sales','discontinuation_announced','engine_change_announced','confirmed_ended','planned_end_passed','years_since_announcement']
feature_sets={'family only':(base_n,base_c),'engine + trim':(engine_n,engine_c),'engine + market history':(engine_n+history_n,engine_c),'engine + market + dated supply':(engine_n+history_n+meta_n,engine_c)}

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
winner=min(res,key=lambda r:r['validation']['mae']);rich=min([r for r in res if r['features'] in ['engine + market history','engine + market + dated supply']],key=lambda r:r['validation']['mae']);family=min([r for r in res if r['features']=='engine + trim'],key=lambda r:r['validation']['mae']);full_candidate=min([r for r in res if r['features']=='engine + market + dated supply'],key=lambda r:r['validation']['mae'])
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
 meta,evidence=metadata(f,y,tr,'2026-12-18');x.update(meta);x.update(history_features(f,f.split(' / ')[0],y,b,'A',8));
 if name=='2024 BMW 840i GC':
  x.update(family_momentum=0,family_momentum_known=0) # no generation-specific validated momentum; old E31 is not a comparable
 profiles_out[name]={'evidence':evidence,'features':x,'sales':int(fil.sum()),'recent_sales':count,'family_recent':fc,'latest_year':latest,'pairs':{str(h):int((matched.horizon==h).sum()) for h in (1,2,3)},'same_year_sales':int((fil&(d.year==y)&(d.body==b)&(d.trans=='A')).sum())}
 for h in (1,2,3):fixtures.append((name,{**x,'log_age':math.log1p(2027-y),'log_miles':math.log1p(3),'delta_miles':math.log1p((30000+15000*h)/10000)-math.log1p(3),'log_price':math.log(price),'horizon':h,'make':f.split(' / ')[0],'family':f,'body':b,'trans':'A'}))
rich_meta,richfit=export(rich);family_meta,famfit=export(family);full_meta,fullfit=export(full_candidate)
for meta,model in [(rich_meta,richfit),(family_meta,famfit),(full_meta,fullfit)]:meta['fixtures']=[{'name':name,'features':x,'prediction':float(v)} for (name,x),v in zip(fixtures,model.predict(pd.DataFrame([x for _,x in fixtures])))]
out={'sales':len(d),'pairs':len(q),'train':len(train),'validation':len(val),'test':len(test),'horizon_counts':{stage:{str(h):int((data.horizon==h).sum()) for h in (1,2,3)} for stage,data in [('train',train),('validation',val),('test',test)]},'results':res,'selected':winner,'rich':rich_meta,'family':family_meta,'full':full_meta,'coverage':{stage:{col:int(data[col].sum()) for col in ['known_production','known_vintage_production','known_us_sales','discontinuation_announced','engine_change_announced','confirmed_ended','planned_end_passed','own_momentum_known','family_momentum_known']} for stage,data in [('train',train),('validation',val),('test',test),('all',q)]},'metadata_sources':{'production':production,'retail':retail,'events':events},'profiles':profiles_out,'baseline':metrics(test,np.zeros(len(test))),'source_blob':'074050da465635f489f4a51b9b4a73b1fb304d4e'}
Path(a.output).write_text(json.dumps(out,separators=(',',':')))
print(json.dumps({k:v for k,v in out.items() if k not in ['rich','family','full','results','metadata_sources']},indent=2),flush=True)
