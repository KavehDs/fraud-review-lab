// Run the embedded dashboard logic against each of the nine selector states.
const fs = require('node:fs');
const vm = require('node:vm');
const assert = require('node:assert/strict');
const html = fs.readFileSync('reports/dashboard.html','utf8');
const ids = [...html.matchAll(/id="(\w+)"/g)].map(m=>m[1]);
const nodes = Object.fromEntries(ids.map(id=>[id,{}]));
const data = JSON.parse(fs.readFileSync('reports/results.json','utf8'));
nodes.period.value='final';
nodes.method.value='new';
vm.runInNewContext(html.split('<script>')[1].split('</script>')[0],
  {document:{getElementById:id=>nodes[id]}},{timeout:2000});
for (const m of ['6','7','final']) {
  for (const k of ['new','previous','reference']) {
    nodes.period.value=m;
    nodes.method.value=k;
    nodes.method.onchange();
    const r=data.periods[m][k];
    assert(nodes.metrics.innerHTML.includes(r.tp.toLocaleString('en-US')));
    assert(nodes.metrics.innerHTML.includes((r.gap*100).toFixed(2)+' pp'));
    assert.equal(nodes.comparison.innerHTML.match(/<tr/g).length,4);
    assert(!/undefined|NaN/.test(JSON.stringify(nodes)));
  }
}
console.log('Verified all nine dashboard states');
