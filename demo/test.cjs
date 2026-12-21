const fs=require('node:fs'),assert=require('node:assert/strict');
const {pathToFileURL}=require('node:url');
const {chromium}=require('playwright');
const source=require('../reports/results.json').periods;
(async()=>{
 const browser=await chromium.launch({executablePath:process.env.CHROME_PATH,headless:true});
 try {
 const p=await browser.newPage({viewport:{width:1390,height:1010}});
 p.setDefaultTimeout(7500);
 const errors=[];
 p.on('pageerror',err=>{errors.push(err.message);console.error(err.message)});
 p.on('request',req=>{if(!req.url().startsWith('file:'))errors.push(req.url())});
 await p.goto(pathToFileURL('dist/index.html').href);
 await p.screenshot({path:'dist/overview.png',fullPage:true});
 for(const period of ['final','6','7'])for(const model of ['new','reference','previous']){
   await p.selectOption('#model',model);
   await p.click('[data-p="'+period+'"]');
   const a=source[period][model],b=source[period].legacy;
   const num=x=>x.toLocaleString('en-US');
   for(let i=0;i<4;i++){
     await p.click('nav [data-tab="'+i+'"]');
     const txt=await p.innerText('#view');
     assert(!/NaN|undefined|Infinity/.test(txt));
     if(i===0)assert.deepEqual(await p.locator('.metric strong').allTextContents(),[num(a.tp),num(a.reviews),(100*a.recall).toFixed(2)+'%',num(a.fp)]);
     if(i===1)assert.deepEqual((await p.locator('.metric strong').allTextContents()).slice(2).map(Number),[a.younger.tp-b.younger.tp,a.older.tp-b.older.tp]);
     if(i===2)assert.equal(await p.locator('tbody tr').count(),7);
     if(i===3)assert.equal(await p.locator('#checks .line').count(),4);
   }
 }
 await p.fill('[data-rule="0"]','25');await p.click('#reset');
 assert.equal(await p.inputValue('[data-rule="0"]'),'1');
 const [file]=await Promise.all([p.waitForEvent('download'),p.click('#export')]);
 const lines=fs.readFileSync(await file.path(),'utf8').trim().split('\n');
 assert.equal(lines.length,13);assert(lines[1].startsWith('month_7,Original LightGBM,All,'));
 await p.reload();
 for(const width of [360,768,1024]){
   await p.setViewportSize({width,height:850});
   for(let i=0;i<4;i++){
     await p.click('nav [data-tab="'+i+'"]');
     assert(await p.evaluate(()=>document.documentElement.scrollWidth<=innerWidth),'overflow '+width+' '+i);
   }
 }
 assert.deepEqual(errors,[]);
 await p.setViewportSize({width:1200,height:630});
 const img=fs.readFileSync('dist/overview.png').toString('base64');
 await p.setContent(`<!doctype html><meta charset="utf-8"><style>
 body{margin:0;padding:62px;background:radial-gradient(circle at 75% 30%,#2c408a,#11203c 72%);color:white;font:26px "Segoe UI",Arial;overflow:hidden;min-height:630px;box-sizing:border-box}
 strong{color:#b4c3ff;letter-spacing:3px;font-size:19px}
 h1{font-size:76px;letter-spacing:-3px;line-height:1.04;margin:62px 0 25px}
 p{line-height:1.4;color:#d4e1fc}b{position:absolute;bottom:62px;font-size:24px}
 img{position:absolute;left:568px;top:66px;width:810px;border-radius:20px;box-shadow:0 12px 50px #06102688;border:1px solid #536cb1}
 </style><strong>INTERACTIVE CASE STUDY</strong><h1>Fraud<br>Review Lab</h1><p>205,011 synthetic applications.<br>Only 5% can be reviewed.<br>Which model would you trust?</p><b>Kaveh Kazemi</b><img src="data:image/png;base64,${img}">`);
 await p.screenshot({path:'dist/share.png'});
 console.log('Passed 36 states, three responsive widths, CSV, offline and criteria checks.');
 }finally{await browser.close()}
})();
