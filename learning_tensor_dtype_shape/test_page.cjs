// Check the embedded, actual page model without third-party packages.
const fs = require('node:fs');
const vm = require('node:vm');
const assert = require('node:assert/strict');
const path = require('node:path');
const {execFileSync} = require('node:child_process');
const file = path.join(__dirname, 'index.html');
assert.ok(fs.existsSync(file), 'index.html must provide the interactive learning model');
const html = fs.readFileSync(file, 'utf8');
const script = html.match(/<script id="numerical-model">([\s\S]*?)<\/script>/);
assert.ok(script, 'the numerical model must be embedded for offline use');
const context = vm.createContext({});
vm.runInContext(script[1], context);
const check = expr => assert.ok(vm.runInContext(expr, context), expr);
check('quantize(1.00048828125,"fp16") === 1');
check('quantize(1.00146484375,"fp16") === 1.001953125');
check('quantize(65504,"fp16") === 65504');
check('quantize(65520,"fp16") === Infinity');
check('quantize(2**-24,"fp16") === 2**-24');
check('quantize(2**-25,"fp16") === 0');
check('quantize(1.00390625,"bf16") === 1');
check('quantize(70000,"bf16") === 70144');
check('Number.isNaN(quantize(NaN,"bf16"))');
check('layerNorm([1,2,3,4],"fp32","fp32",1e-5).variance === 1.25');
check('layerNorm([7,7,7,7],"fp16","fp32",1e-5).output.every(x=>x===0)');
check('layerNorm([1000,1000.1,1000.2,1000.3],"bf16","fp32",1e-5).output.every(x=>x===0)');
check('layerNorm([60000,-60000,60000,-60000],"fp16","fp16",1e-5).variance === Infinity');
check('Number.isFinite(layerNorm([60000,-60000,60000,-60000],"fp16","fp32",1e-5).variance)');
check('layerNorm([7,7],"fp32","fp32",0).output.every(Number.isNaN)');
check('matmulStep(0,0,1) === 19 && matmulStep(1,1,1) === 50');
// Independent binary16 oracle: Python's struct conversion, not the JS algorithm.
const vectors = JSON.parse(execFileSync('python', ['-B', '-c', `
import json, math, random, struct
rng=random.Random(20261006)
xs=[rng.uniform(-2,2)*2**rng.randint(-30,17) for _ in range(2000)]
for j in range(1024):
    tie=1+(j+0.5)*2**-10
    xs.extend([tie,math.nextafter(tie,-math.inf),math.nextafter(tie,math.inf),-tie])
def half(x):
    try: return struct.unpack('<e',struct.pack('<e',x))[0]
    except OverflowError: return 'Infinity' if x>0 else '-Infinity'
print(json.dumps([[x,half(x)] for x in xs]))
`], {encoding:'utf8'}));
for (const [x, expected] of vectors) {
  const value=vm.runInContext(`quantize(${x},"fp16")`, context);
  assert.equal(Number.isFinite(value)?value:String(value), expected, `half oracle x=${x}`);
}
for (const width of [1,31,32,33,1024,1025,2048,4096]) {
  for (const block of [32,128,256,1024]) {
    const visits = vm.runInContext(`Array.from({length:${block}},(_,tid)=>threadColumns(tid,${width},${block})).flat()`, context);
    assert.equal(visits.length, width);
    assert.equal(new Set(visits).size, width);
    assert.ok(visits.every(x => x >= 0 && x < width));
  }
}
assert.ok(!/<script[^>]+src=|<link[^>]+stylesheet/i.test(html), 'offline page must not need external assets');
console.log(`PASS: rounding (${vectors.length} independent half oracle cases), LayerNorm, matmul, 32 thread coverage cases, offline assets`);
