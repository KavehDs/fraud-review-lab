const fs=require('node:fs');
const {periods}=require('../reports/results.json');
const read=f=>fs.readFileSync('demo/'+f,'utf8').replaceAll('\r\n','\n');
const data=Object.fromEntries(['6','7','final'].map(k=>[k,periods[k]]));
const html=read('template.html')
 .replace('/*STYLE*/',()=>read('style.css'))
 .replace('/*CODE*/',()=>read('app.js'))
 .replace('/*DATA*/',()=>JSON.stringify(data).replaceAll('<','\\u003c'));
fs.mkdirSync('dist',{recursive:true});
fs.writeFileSync('dist/index.html',html);
fs.writeFileSync('dist/.nojekyll','');
