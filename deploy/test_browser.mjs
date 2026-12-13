// Ukur model int8 langsung di Chrome, dengan halaman demo yang sama seperti di Space.
//   python -m http.server 7862          (dari folder proyek, di terminal lain)
//   npm install --no-save playwright-core
//   node deploy/test_browser.mjs
// Hasil: results/onnx_int8_browser.json
import fs from "node:fs";
import { chromium } from "playwright-core";

const L = ["positive", "neutral", "negative"];
const rows = fs.readFileSync("data/smsa_test.tsv", "utf8").split(/\r?\n/).filter(Boolean).map((r) => r.split("\t"));
const int8py = JSON.parse(fs.readFileSync("results/onnx_int8.json", "utf8")).test.int8;

const browser = await chromium.launch({ channel: "chrome" });
const page = await browser.newPage();
await page.goto("http://localhost:7862/deploy/space-static/index.html");
const pred = await page.evaluate(async (texts) => {
  const out = [];
  for (const t of texts) out.push((await window.predictSentiment(t))[0].label);
  return out;
}, rows.map((r) => r[0]));

const cm = L.map((a) => L.map((b) => rows.filter((r, i) => r[1] === a && pred[i] === b).length));
const f1 = L.map((_, k) => (2 * cm[k][k]) / (cm[k].reduce((a, b) => a + b) + cm.reduce((a, r) => a + r[k], 0)));
const result = {
  runtime: `Transformers.js 4.3.2, WASM, Chrome ${browser.version()}`,
  n: rows.length,
  macro_f1: f1.reduce((a, b) => a + b) / 3,
  accuracy: rows.filter((r, i) => r[1] === pred[i]).length / rows.length,
  confusion: cm,
  python_int8_macro_f1: int8py.macro_f1,
  predictions: pred,
};
fs.writeFileSync("results/onnx_int8_browser.json", JSON.stringify(result) + "\n");
console.log({ ...result, predictions: undefined });
await browser.close();
