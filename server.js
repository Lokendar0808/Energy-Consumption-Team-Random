const http = require('http');
const fs = require('fs');
const path = require('path');

const ROOT = __dirname;
const PORT = Number(process.env.PORT || 5173);
const DATASET = path.join(ROOT, 'Energy_dataset.csv');

function csv(text) {
  const lines = text.trim().split(/\r?\n/); const headers = lines.shift().split(',').map(x => x.trim());
  return lines.map(line => { const values = []; let cur='', quoted=false;
    for (let i=0;i<line.length;i++) { const c=line[i]; if(c==='"') quoted=!quoted; else if(c===','&&!quoted){values.push(cur);cur=''}else cur+=c; } values.push(cur);
    return Object.fromEntries(headers.map((h,i)=>[h,(values[i]??'').trim()]));
  });
}
function rng(seed=42) { let s=seed>>>0; return () => ((s=(s*1664525+1013904223)>>>0)/4294967296); }
function mean(a){return a.length?a.reduce((s,v)=>s+v,0)/a.length:0}
function median(a){const b=[...a].sort((x,y)=>x-y),n=b.length;return n? (n%2?b[(n-1)/2]:(b[n/2-1]+b[n/2])/2):0}
function quantile(a,q){const b=[...a].sort((x,y)=>x-y); if(!b.length)return 0; const p=(b.length-1)*q,l=Math.floor(p),u=Math.ceil(p); return b[l]+(b[u]-b[l])*(p-l)}
function num(v){const x=Number(v);return Number.isFinite(x)?x:null}
function pearson(x,y){const mx=mean(x),my=mean(y); let n=0,a=0,b=0; for(let i=0;i<x.length;i++){const dx=x[i]-mx,dy=y[i]-my;a+=dx*dy;b+=dy*dy;n+=dx*dx} return n&&a&&b?b/Math.sqrt(n*a):0}
function fmt(v,d=2){return Number.isFinite(v)?Number(v.toFixed(d)):0}

class FeatureEncoder {
  constructor(rows) {
    this.numeric = ['voltage_V','current_A','power_factor','reactive_power_kVAR','frequency_Hz','machine_utilization_%','production_output_units','operator_count','material_usage_kg','ambient_temp_C','humidity_%'].filter(c=>rows.some(r=>num(r[c])!==null));
    this.categorical = ['machine_id','operation_id','shift_type','production_mode'].filter(c=>rows.some(r=>r[c]!==undefined));
    this.means = Object.fromEntries(this.numeric.map(c=>[c,mean(rows.map(r=>num(r[c])).filter(v=>v!==null))]));
    this.categories = Object.fromEntries(this.categorical.map(c=>[c,[...new Set(rows.map(r=>r[c]||'Unknown'))].sort()]));
    this.names=[...this.numeric,'hour','day','day_of_week','month','weekend'];
    for(const c of this.categorical) for(const value of this.categories[c].slice(1)) this.names.push(`${c}: ${value}`);
  }
  encode(row){
    const date=new Date(row.timestamp); const valid=!isNaN(date); const a=this.numeric.map(c=>num(row[c])??this.means[c]);
    a.push(valid?date.getHours():0,valid?date.getDate():1,valid?date.getDay():0,valid?date.getMonth()+1:1,valid&&[0,6].includes(date.getDay())?1:0);
    for(const c of this.categorical){const value=row[c]||'Unknown'; for(const cat of this.categories[c].slice(1))a.push(value===cat?1:0)} return a;
  }
  public(){return {numeric:this.numeric,categorical:this.categorical,means:this.means,categories:this.categories,featureNames:this.names}}
}
function scaledFit(X,y){
  const cols=X[0].length, mu=[],sd=[]; for(let j=0;j<cols;j++){const v=X.map(r=>r[j]);mu[j]=mean(v);sd[j]=Math.sqrt(mean(v.map(x=>(x-mu[j])**2)))||1}
  const z=X.map(r=>r.map((v,j)=>(v-mu[j])/sd[j])); let w=Array(cols).fill(0), b=mean(y); const rate=.035/Math.sqrt(cols), n=X.length;
  for(let it=0;it<1500;it++){const dw=Array(cols).fill(0); let db=0; for(let i=0;i<n;i++){const e=b+z[i].reduce((s,v,j)=>s+w[j]*v,0)-y[i];db+=e;for(let j=0;j<cols;j++)dw[j]+=e*z[i][j]} b-=rate*2*db/n;for(let j=0;j<cols;j++)w[j]-=rate*2*dw[j]/n}
  return {type:'Linear Regression',predict:x=>b+x.reduce((s,v,j)=>s+w[j]*((v-mu[j])/sd[j]),0),importance:w.map((v,j)=>Math.abs(v/sd[j])),bias:b};
}
function variance(indices,y){const m=mean(indices.map(i=>y[i]));return mean(indices.map(i=>(y[i]-m)**2))}
function buildTree(X,y,indices,depth,opt,importances){const vals=indices.map(i=>y[i]), value=mean(vals); if(depth>=opt.maxDepth||indices.length<=opt.minSamples||variance(indices,y)<1e-7)return {value};
  const p=X[0].length, features=[...Array(p).keys()]; for(let i=features.length-1;i>0;i--){const j=Math.floor(opt.random()*(i+1));[features[i],features[j]]=[features[j],features[i]]} features.length=Math.min(opt.maxFeatures,p);
  let best=null, base=variance(indices,y);
  for(const f of features){const ordered=[...indices].sort((a,b)=>X[a][f]-X[b][f]); const candidates=[]; for(let k=1;k<7;k++){const ix=Math.floor(k*ordered.length/7);if(ix>0&&ix<ordered.length)candidates.push((X[ordered[ix-1]][f]+X[ordered[ix]][f])/2)}
    for(const t of candidates){const l=[],r=[];for(const i of indices)(X[i][f]<=t?l:r).push(i);if(l.length<opt.minLeaf||r.length<opt.minLeaf)continue;const score=(l.length*variance(l,y)+r.length*variance(r,y))/indices.length;if(!best||score<best.score)best={f,t,l,r,score};}
  }
  if(!best)return {value}; importances[best.f]+=(base-best.score)*indices.length; return {value,f:best.f,t:best.t,left:buildTree(X,y,best.l,depth+1,opt,importances),right:buildTree(X,y,best.r,depth+1,opt,importances)};
}
function treePredict(node,x){while(node.f!==undefined)node=x[node.f]<=node.t?node.left:node.right;return node.value}
function treeFit(X,y,name,settings,seed){const random=rng(seed),n=X.length,p=X[0].length,indices=[...Array(n).keys()], imp=Array(p).fill(0); const root=buildTree(X,y,indices,0,{...settings,random},imp);return {type:name,predict:x=>treePredict(root,x),importance:imp};}
function forestFit(X,y){const count=35,p=X[0].length,trees=[],total=Array(p).fill(0),random=rng(847);for(let k=0;k<count;k++){const inds=Array.from({length:X.length},()=>Math.floor(random()*X.length)),imp=Array(p).fill(0);const root=buildTree(X,y,inds,0,{maxDepth:9,minSamples:12,minLeaf:6,maxFeatures:Math.max(2,Math.round(Math.sqrt(p))),random},imp);trees.push(root);imp.forEach((v,j)=>total[j]+=v)}return {type:'Random Forest Regression',predict:x=>mean(trees.map(t=>treePredict(t,x))),importance:total.map(v=>v/count)}}
function metrics(actual,predicted){const n=actual.length, errors=actual.map((v,i)=>v-predicted[i]);const mae=mean(errors.map(Math.abs)),rmse=Math.sqrt(mean(errors.map(e=>e*e))),m=mean(actual),ss=actual.reduce((s,v)=>s+(v-m)**2,0),res=errors.reduce((s,e)=>s+e*e,0);const possible=actual.filter(v=>v!==0).map((v,i)=>Math.abs(errors[i]/v));return {MAE:fmt(mae),RMSE:fmt(rmse),R2:fmt(ss?1-res/ss:0,4),MAPE:fmt(mean(possible)*100)}}
function group(rows,key){const map=new Map();for(const r of rows){const k=r[key]||'Unknown';if(!map.has(k))map.set(k,[]);map.get(k).push(r)}return [...map].map(([name,a])=>{const energy=a.map(r=>r.energy),prod=a.map(r=>r.production),util=a.map(r=>r.utilization);const p=energy.reduce((s,v,i)=>s+(prod[i]>0?v/prod[i]:0),0),valid=prod.filter(v=>v>0).length;return {name,records:a.length,totalEnergy:fmt(energy.reduce((s,v)=>s+v,0)),avgEnergy:fmt(mean(energy)),peakEnergy:fmt(Math.max(...energy)),avgUtilization:fmt(mean(util)),production:fmt(prod.reduce((s,v)=>s+v,0)),intensity:fmt(valid?p/valid:0),anomalies:a.filter(r=>r.anomaly).length}})}
function train(){
  if(!fs.existsSync(DATASET))throw new Error('Energy_dataset.csv was not found beside server.js.'); const raw=csv(fs.readFileSync(DATASET,'utf8')); if(!raw.length)throw new Error('The dataset is empty.'); if(!('energy_kWh' in raw[0]))throw new Error('Required target column energy_kWh is missing.');
  const rows=raw.map(r=>({...r,energy:num(r.energy_kWh),production:num(r.production_output_units)||0,utilization:num(r['machine_utilization_%'])||0})).filter(r=>r.energy!==null);if(rows.length<20)throw new Error('At least 20 valid energy_kWh rows are required.');
  const encoder=new FeatureEncoder(rows), shuffled=[...rows].sort(()=>rng(42)()-.5),cut=Math.floor(rows.length*.8),trainRows=shuffled.slice(0,cut),testRows=shuffled.slice(cut),X=trainRows.map(r=>encoder.encode(r)),y=trainRows.map(r=>r.energy),xt=testRows.map(r=>encoder.encode(r)),yt=testRows.map(r=>r.energy);
  const models=[scaledFit(X,y),treeFit(X,y,'Decision Tree Regression',{maxDepth:8,minSamples:14,minLeaf:7,maxFeatures:X[0].length},144),forestFit(X,y)]; const evaluated=models.map(m=>({...m,metrics:metrics(yt,xt.map(x=>m.predict(x)))})); evaluated.sort((a,b)=>a.metrics.RMSE-b.metrics.RMSE);const best=evaluated[0];
  const q1=quantile(rows.map(r=>r.energy),.25),q3=quantile(rows.map(r=>r.energy),.75),upper=q3+1.5*(q3-q1),base=mean(rows.map(r=>r.energy)); for(const r of rows){r.predicted=best.predict(encoder.encode(r));r.baseline=num(r.forecast_energy_kWh)??base;r.deviation=(r.energy-r.baseline)/(r.baseline||1)*100;r.anomaly=r.energy>upper;r.severity=!r.anomaly?'Normal':r.energy>upper+(q3-q1)?'Critical':'Warning';r.intensity=r.production>0?r.energy/r.production:null}
  const importance=(best.importance||[]).map((v,i)=>({feature:encoder.names[i],importance:v})).sort((a,b)=>b.importance-a.importance);const corr=encoder.numeric.map(c=>({feature:c,correlation:fmt(pearson(rows.map(r=>num(r[c])??encoder.means[c]),rows.map(r=>r.energy)),3)})).sort((a,b)=>Math.abs(b.correlation)-Math.abs(a.correlation));
  const machines=group(rows,'machine_id'),shifts=group(rows,'shift_type'),modes=group(rows,'production_mode'); const byEfficiency=[...machines].filter(x=>x.intensity>0).sort((a,b)=>a.intensity-b.intensity),top=[...machines].sort((a,b)=>b.totalEnergy-a.totalEnergy);
  const numeric=encoder.numeric;const heatmap=numeric.map(a=>({feature:a,values:numeric.map(b=>fmt(pearson(rows.map(r=>num(r[a])??0),rows.map(r=>num(r[b])??0)),2))}));
  return {rows,encoder,best,evaluated,upper,stats:{records:rows.length,features:Object.keys(raw[0]).length,numeric,categorical:encoder.categorical},analytics:{machines,shifts,modes,top,efficient:byEfficiency,correlations:corr,importance,heatmap,intensity:{average:fmt(mean(rows.filter(r=>r.intensity!==null).map(r=>r.intensity))),best:byEfficiency[0]?.name||'N/A',worst:byEfficiency.at(-1)?.name||'N/A'},anomalies:rows.filter(r=>r.anomaly),overview:{total:fmt(rows.reduce((s,r)=>s+r.energy,0)),average:fmt(mean(rows.map(r=>r.energy))),peak:fmt(Math.max(...rows.map(r=>r.energy))),utilization:fmt(mean(rows.map(r=>r.utilization))),anomalyCount:rows.filter(r=>r.anomaly).length}}};
}
let app;try{app=train();console.log(`EnergyWise AI ready: ${app.stats.records} real records trained with ${app.best.type}.`)}catch(err){console.error(err);app={error:err.message}}
function modelRows(){return app.evaluated.map(m=>({model:m.type,...m.metrics,best:m.type===app.best.type}))}
function state(energy){const medianEnergy=median(app.rows.map(r=>r.energy));return energy>app.upper?'High':energy>medianEnergy?'Elevated':'Efficient'}
function recommendation(energy){return energy>app.upper?'Inspect load, current draw and machine utilization immediately.':energy>median(app.rows.map(r=>r.energy))?'Review power factor and schedule production during efficient conditions.':'Maintain current settings; this operating point is energy-efficient.'}
function predict(body){const row={...Object.fromEntries(Object.entries(app.encoder.means).map(([k,v])=>[k,v])),...Object.fromEntries(app.encoder.categorical.map(c=>[c,app.encoder.categories[c][0]])),timestamp:new Date().toISOString(),...body};for(const c of app.encoder.numeric){const v=num(row[c]);if(v===null)throw new Error(`${c} must be a valid number.`);row[c]=v}const energy=app.best.predict(app.encoder.encode(row));return {energy:fmt(energy),energyStatus:state(energy),efficiencyStatus:energy<=median(app.rows.map(r=>r.energy))?'Efficient':'Needs attention',riskLevel:energy>app.upper?'High':energy>median(app.rows.map(r=>r.energy))?'Medium':'Low',recommendation:recommendation(energy)}}
function json(res,status,data){res.writeHead(status,{'Content-Type':'application/json','Cache-Control':'no-store'});res.end(JSON.stringify(data))}
const server=http.createServer((req,res)=>{const url=new URL(req.url,`http://${req.headers.host}`);if(app.error)return json(res,500,{error:app.error});if(url.pathname==='/api/summary')return json(res,200,{stats:app.stats,overview:app.analytics.overview,models:modelRows(),bestModel:app.best.type,analytics:app.analytics,config:app.encoder.public(),sample:app.rows[0],trend:app.rows.map(r=>({timestamp:r.timestamp,actual:fmt(r.energy),baseline:fmt(r.baseline),predicted:fmt(r.predicted),anomaly:r.anomaly}))});if(url.pathname==='/api/rows')return json(res,200,{rows:app.rows.map(r=>({...r,energy_kWh:fmt(r.energy),predicted:fmt(r.predicted)}))});if(['POST','PUT'].includes(req.method)&&['/api/predict','/api/what-if'].includes(url.pathname)){let raw='';req.on('data',c=>raw+=c);req.on('end',()=>{try{const body=JSON.parse(raw||'{}');if(url.pathname==='/api/predict')return json(res,200,predict(body));const current=predict(body.current||{}),optimized=predict(body.optimized||{}),diff=current.energy-optimized.energy;return json(res,200,{current,optimized,difference:fmt(diff),saving:fmt(current.energy?diff/current.energy*100:0)});}catch(e){json(res,400,{error:e.message})}});return}let file=url.pathname==='/'?'public/index.html':path.join('public',url.pathname);file=path.join(ROOT,file);if(!file.startsWith(path.join(ROOT,'public')))return json(res,403,{error:'Forbidden'});fs.readFile(file,(err,data)=>{if(err)return json(res,404,{error:'Page not found'});const type=file.endsWith('.css')?'text/css':file.endsWith('.js')?'application/javascript':'text/html';res.writeHead(200,{'Content-Type':type});res.end(data)})});
server.listen(PORT,()=>console.log(`Open http://localhost:${PORT}`));
