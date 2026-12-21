'use strict';
const $=s=>document.querySelector(s);
const names={legacy:'Original LightGBM',reference:'Refitted LightGBM',previous:'Earlier ensemble',new:'Bounded update'};
const n=x=>x.toLocaleString('en-US',{maximumFractionDigits:2});
const signed=x=>x>0?'+'+n(x):n(x);
const pct=x=>(x*100).toFixed(2)+'%';
const pp=x=>(x*100).toFixed(2)+' pp';
const metric=(title,val,sub)=>`<div class="metric"><h3>${title}</h3><strong>${val}</strong><small>${sub}</small></div>`;
const cards=(...items)=>'<div class="cards">'+items.join('')+'</div>';
const callout=(title,body,i,label)=>`<div class="callout"><div><h3>${title}</h3><p>${body}</p></div><button data-tab="${i}">${label} →</button></div>`;
const bar=(ratio,color)=>`<div class="track"><i style="width:${100*ratio}%;background:${color}"></i></div>`;
const table=(heads,rows)=>`<div class="scroll"><table><thead><tr>${heads.map(v=>'<th scope="col">'+v+'</th>').join('')}</tr></thead><tbody>${rows.map(([key,...row])=>`<tr class="${key===model?'selected':''}">${row.map(v=>'<td>'+v+'</td>').join('')}</tr>`).join('')}</tbody></table></div>`;
let model='new',period='final',tab=0;
let a,b,c,d,delta,young,old,lo,hi;
const criteria=[1,0,7];
function interval(){
 const lim=Math.ceil(Math.max(Math.abs(lo),Math.abs(hi),Math.abs(delta))/5)*5;
 const x=v=>240+v/lim*198;
 return `<svg class="interval" viewBox="0 0 480 126" role="img" aria-label="95% paired interval from ${n(lo)} to ${n(hi)}, estimate ${signed(delta)}" font-size="15" fill="#435574">
 <rect x="14" y="6" width="452" height="112" rx="12" fill="#f5f7fc"/>
 <path d="M42 67H438" stroke="#c6d0e3" stroke-width="2"/>
 <path d="M240 16V90" stroke="#8392aa" stroke-dasharray="4 4" stroke-width="2"/>
 <path d="M${x(lo)} 67H${x(hi)}" stroke="#99a9ff" stroke-width="11" stroke-linecap="round"/>
 <path d="M${x(lo)} 55v24 M${x(hi)} 55v24" stroke="#364cd2" stroke-width="2"/>
 <circle cx="${x(delta)}" cy="67" r="9" stroke="white" stroke-width="3" fill="#354bd0"/>
 <g text-anchor="middle"><text x="${x(delta)}" y="39" font-size="21" font-weight="700" fill="#354bd0">${signed(delta)}</text>
 <text x="42" y="105">−${lim}</text><text x="240" y="105">0</text><text x="438" y="105">+${lim}</text></g></svg>`;
}
function impact(){
 const swapped=c.all.entered;
 return cards(metric('Frauds flagged',n(a.tp),'of '+n(a.tp+a.fn)+' labeled frauds'),metric('Review slots',n(a.reviews),n(a.n)+' applications'),metric('Recall',pct(a.recall),pct(b.recall)+' baseline'),metric('False alerts',n(a.fp),signed(a.fp-b.fp)+' vs baseline'))+
 `<div class="pair"><article class="box"><div class="row"><h2>Inside the review queue</h2><span class="badge">${pct(swapped/a.reviews)} replaced</span></div>
 <div class="line"><b>${n(a.reviews-swapped)} shared</b><b>${n(swapped)} swapped</b></div>
 <div class="track"><i style="width:${100*(1-swapped/a.reviews)}%;background:#4055da"></i><i style="flex:1;background:#f3ad42"></i></div>
 <div class="flow"><div class="pos"><b>+${c.all.gained}</b><span>Frauds gained</span></div><div class="neg"><b>−${c.all.lost}</b><span>Frauds lost</span></div></div>
 <p>Each new referral displaced one application. The two rankings flagged ${n(a.tp-c.all.gained)} frauds in common.</p></article>
 <article class="box"><div class="row"><h2>Net change in frauds flagged</h2><span class="badge">95% interval</span></div>
 ${interval()}<h3>Paired estimate &nbsp; ${signed(delta)} &nbsp; [${signed(lo)}, ${signed(hi)}]</h3>
 <p class="caption">${lo<=0&&hi>=0?'The interval includes zero. A gain is uncertain.':'The interval excludes zero for these queues.'} Based on 10,000 paired bootstrap draws with rankings held fixed.</p></article></div>`+
 callout('Who gains from the change?',`Frauds flagged changed by ${signed(young)} for applicants under 50 and ${signed(old)} for those aged 50+. The false-positive rate gap moved from ${pp(b.gap)} to ${pp(a.gap)}.`,1,'Explore age groups');
}
function age(){
 function group(key,label,change){
  const u=b[key],v=a[key];
  const bars=[['Original',u,'#9babc7'],['Challenger',v,'#4055da']].map(([l,z,color])=>`<div><span>${l}</span>${bar(z.fpr/.15,color)}<b>${pct(z.fpr)}</b></div>`).join('');
  return `<article class="box"><div class="row"><h2>${label}</h2><span class="badge">${n(v.n)} applications</span></div>
  <div class="bar">${bars}</div><p>False-positive rate · shared scale from 0% to 15%</p>
  ${table(['Outcome','Original','Challenger','Change'],[['','Frauds flagged',n(u.tp),n(v.tp),signed(change)],['','Frauds missed',n(u.fn),n(v.fn),signed(v.fn-u.fn)],['','False alerts',n(u.fp),n(v.fp),signed(v.fp-u.fp)],['','Review slots',n(u.reviews),n(v.reviews),signed(v.reviews-u.reviews)]])}
  <p class="caption">${n(c[key].gained)} frauds gained and ${n(c[key].lost)} lost among exchanged referrals.</p></article>`;
 }
 const bounds=c.paired.gap_change_ci;
 return cards(metric('Age gap',pp(a.gap),pp(b.gap)+' baseline'),metric('Gap change',pp(a.gap-b.gap),'Absolute FPR gap'),metric('Under 50',signed(young),'Change in frauds flagged'),metric('Age 50+',signed(old),'Change in frauds flagged'))+
 '<div class="pair">'+group('younger','Under 50',young)+group('older','Age 50+',old)+'</div>'+
 callout('How to read the gap',`False-positive rate (FPR) is the fraction of legitimate applications referred for review. The gap is the absolute difference between groups in percentage points. The paired 95% interval for its change is ${pp(bounds[0])} to ${pp(bounds[1])}. A smaller gap alone cannot establish fairness.`,3,'Test a decision');
}
function compare(){
 const rows=Object.entries(names).map(([k,l])=>{
  const v=d[k];return [k,l,n(v.reviews),n(v.tp),n(v.fn),n(v.fp),pct(v.precision),pct(v.recall),pp(v.gap)];
 });
 const months=['6','7','final'].map(m=>{
  const s=periods[m],r=s[model+'_vs_legacy'];
  return [period===m?model:'',m==='final'?'Both months':'Month '+m,n(s.legacy.tp),n(s[model].tp),r.all.gained,r.all.lost,signed(s[model].tp-s.legacy.tp),r.paired.tp_change_ci.map(signed).join(' to ')];
 });
 return `<article class="box"><h2>Same capacity, four rankings</h2><p>Each month contributes the integer part of 5% of its applications. Precision measures the share of referrals labeled as fraud.</p>
 ${table(['Ranking','Reviews','Flagged frauds','Missed frauds','False alerts','Precision','Recall','Age gap'],rows)}</article>
 <article class="box space"><h2>Monthly consistency</h2><p>${names[model]} compared with the original. The highlighted row is the selected period.</p>
 ${table(['Period','Original','Challenger','Gained','Lost','Net','95% interval'],months)}
 <p class="caption">Periods are dataset indices. Combined rates use pooled counts. Uncertainty excludes retraining, model selection and future shifts.</p></article>
 <div class="space">${callout('Why keep a baseline?','The original LightGBM used data through month 4. Newer components used labels through month 5. The bounded update limits the influence of a refit and an age-excluded XGBoost component. The combined ranking can still reflect age.',0,'See queue impact')}</div>`;
}
function decision(){
 const labels=['Minimum additional frauds flagged','Maximum frauds lost per group (net)','Maximum FPR gap (pp)'];
 const sliders=criteria.map((v,i)=>`<label>${labels[i]}<output id="out${i}">${v}</output><input type="range" min="0" max="${[30,30,15][i]}" step="${i===2?.1:1}" data-rule="${i}" value="${v}"></label>`).join('');
 return `<div class="pair"><article class="box gates"><h2>Set your review criteria</h2><p>Illustrative thresholds for the selected period. These controls leave model outcomes unchanged.</p>${sliders}<button id="reset">Reset criteria</button></article>
 <article class="box"><h2>Would the challenger qualify?</h2><p>Three thresholds plus a fixed check for evidence of improvement.</p><div id="checks"></div></article></div>`+
 callout('Research recommendation','Keep the original queue during a parallel evaluation on fresh, fully labeled periods. Agree on service and subgroup criteria before measuring outcomes. Passing this simulation does not authorize deployment.',2,'Compare rankings');
}
function check(){
 const decline=Math.max(0,-young,-old);
 const rules=[['Net gain',signed(delta),delta>=criteria[0]],['Largest group decline',decline,decline<=criteria[1]],['FPR gap',pp(a.gap),a.gap*100<=criteria[2]],['95% lower bound > 0',signed(lo),lo>0]];
 $('#checks').innerHTML=rules.map(([l,v,pass])=>`<div class="line"><span>${l}</span><b class="${pass?'pos':'neg'}">${v} · ${pass?'Pass':'Fail'}</b></div>`).join('')+`<h3 class="space">${rules.filter(x=>x[2]).length} of 4 checks passed</h3><p>Comparisons use unrounded values.</p>`;
}
function render(){
 d=periods[period];a=d[model];b=d.legacy;c=d[model+'_vs_legacy'];
 delta=a.tp-b.tp;young=a.younger.tp-b.younger.tp;old=a.older.tp-b.older.tp;
 [lo,hi]=c.paired.tp_change_ci;
 document.querySelectorAll('nav button').forEach(el=>el.setAttribute('aria-pressed',+el.dataset.tab===tab));
 document.querySelectorAll('[data-p]').forEach(el=>el.setAttribute('aria-pressed',el.dataset.p===period));
 $('#view').innerHTML=[impact,age,compare,decision][tab]();
 if(tab===3){
  check();
  document.querySelectorAll('[data-rule]').forEach(el=>el.oninput=()=>{
   const i=el.dataset.rule;criteria[i]=+el.value;$('#out'+i).value=el.value;check();
  });
  $('#reset').onclick=()=>{criteria.splice(0,3,1,0,7);render()};
 }
}
$('#model').onchange=e=>{model=e.target.value;render()};
document.addEventListener('click',e=>{
 const el=e.target.closest('button');
 if(!el)return;
 if(el.dataset.p){period=el.dataset.p;render()}
 if(el.dataset.tab!==undefined){
  const jump=el.closest('.callout');tab=+el.dataset.tab;render();
  if(jump)$('nav').scrollIntoView();
 }
});
$('#export').onclick=()=>{
 const rows=[['period','ranking','group','applications','reviews','frauds_flagged','frauds_missed','false_alerts','true_negatives','precision','recall','false_positive_rate']];
 for(const [k,l] of Object.entries(names))for(const g of ['all','younger','older']){
  const v=g==='all'?d[k]:d[k][g];
  rows.push([period==='final'?'months_6_7':'month_'+period,l,{all:'All',younger:'Under 50',older:'Age 50+'}[g],v.n,v.reviews,v.tp,v.fn,v.fp,v.tn,v.precision,v.recall,v.fpr]);
 }
 const link=document.createElement('a');
 link.download='fraud-review-'+period+'.csv';
 link.href=URL.createObjectURL(new Blob([rows.map(r=>r.join(',')).join('\r\n')+'\r\n'],{type:'text/csv'}));
 link.click();setTimeout(()=>URL.revokeObjectURL(link.href),2000);
};
render();
