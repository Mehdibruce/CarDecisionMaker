"""Train a one-year auction cohort return benchmark (not VIN-level appreciation).
Usage: python train_collectibility.py auctions.json --output ml-model.json
Source: MattSnively/CarsAndBidsData public/data/auctions.json (schema v6).
A reduced JSONL of [year, make, model, price, mileage, body, transmission, month]
is also accepted for reproducibility. No source transaction rows are republished.
"""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.metrics import mean_absolute_error

p=argparse.ArgumentParser()
p.add_argument("source", type=Path)
p.add_argument("--output", type=Path, default=Path("ml-model.json"))
args=p.parse_args()
if args.source.suffix==".jsonl":
    records=[json.loads(line) for line in args.source.read_text().splitlines() if line.strip()]
else:
    raw=json.loads(args.source.read_text())
    assert raw["meta"]["schema_version"]==6 and raw["meta"]["epoch"]=="2021-08"
    records=[[r[0],raw["makes"][r[1]],r[2],r[3],r[4],raw["bodies"][r[9]],r[10],r[11]] 
             for r in raw["records"] if r[7]==1 and 2000<=r[3]<=300000 and 0<r[4]<300000
             and 1980<=r[0]<=2026 and 0<=r[11]<60 and 0<=r[9]<len(raw["bodies"]) and r[10] in ("A","M")]
df=pd.DataFrame(records,columns=["year","make","model","price","mileage","body","trans","month"])
df["family"]=df.make+" / "+df.model
df["period"]=df.month//12
# Five full Aug-Jul periods; ignore partial 2026-27. Match make/model/year/body/transmission.
group=["family","year","body","trans","period"]
agg=df.groupby(group,as_index=False).agg(price=("price","median"),miles=("mileage","median"),count=("price","size"))
agg=agg[agg["count"]>=2]
a=agg.copy()
b=agg.copy(); b["period"]-=1
pairs=a.merge(b,on=group,suffixes=("_0","_1"))
# Start of later 12-month observation window is one year after start of prior.
# Age uses midpoint of Aug-Jul initial window, approximately model year at start + 1.
pairs["age"]= (2022+pairs.period-pairs.year).clip(lower=0)
pairs["log_age"]=np.log1p(pairs.age)
pairs["log_miles"]=np.log1p(pairs.miles_0/10000)
pairs["delta_miles"]=np.log1p(pairs.miles_1/10000)-pairs.log_miles
pairs["log_price"]=np.log(pairs.price_0)
pairs["target"]=np.log(pairs.price_1/pairs.price_0)
nums=["log_age","log_miles","delta_miles","log_price"]
cats=["family","body","trans"]
features=nums+cats
def make(alpha):
    return make_pipeline(ColumnTransformer([("n",StandardScaler(),nums),("c",OneHotEncoder(handle_unknown="ignore"),cats)]),Ridge(alpha=alpha))
def fit(rows,alpha):
    return make(alpha).fit(rows[features],rows.target)
def metrics(rows,pred):
    actual=rows.target.to_numpy()
    return {"n":len(rows),"mae_pct_points":float(mean_absolute_error(np.expm1(actual)*100,np.expm1(pred)*100)),
            "direction_accuracy":float(np.mean((pred>0)==(actual>0)))}
train=pairs[pairs.period<=1];val=pairs[pairs.period==2];test=pairs[pairs.period==3]
selected=min([.1,1,5,20,100,500],key=lambda alpha:metrics(val,fit(train,alpha).predict(val[features]))["mae_pct_points"])
held=fit(pairs[pairs.period<=2],selected)
test_metrics=metrics(test,held.predict(test[features]))
zero_metrics=metrics(test,np.zeros(len(test)))
model=fit(pairs,selected)
pre=model[0]; reg=model[1]; scaler=pre.named_transformers_["n"]; encoder=pre.named_transformers_["c"]
coefs=reg.coef_; slopes=coefs[:len(nums)]/scaler.scale_
intercept=float(reg.intercept_-np.dot(slopes,scaler.mean_))
cats_out={};i=len(nums)
for name,levels in zip(cats,encoder.categories_):
    cats_out[name]={str(level):float(v) for level,v in zip(levels,coefs[i:i+len(levels)])}
    i+=len(levels)
out={"source":"https://github.com/MattSnively/CarsAndBidsData/blob/main/public/data/auctions.json",
     "source_blob":"bc5a81a750df20bc2ff7adb97bdfaa7ec1c2d5d1","sales":len(df),"pairs":len(pairs),"alpha":selected,"train_pairs":len(train),"validation_pairs":len(val),"test":test_metrics,"zero":zero_metrics,
     "intercept":intercept,"numeric":dict(zip(nums,map(float,slopes))),"categories":cats_out,
     "counts":{f:int((pairs.family==f).sum()) for f in ["Lexus / LC 500","Lexus / IS"]}}
args.output.write_text(json.dumps(out,separators=(",",":")))
print(json.dumps({k:v for k,v in out.items() if k not in ("categories",)},indent=2))
