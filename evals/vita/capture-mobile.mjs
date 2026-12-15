// Exportación local con el runner sintético de Antares. Nunca carga la cuenta de dev.
import { createRequire } from "node:module";
import { readFileSync, writeFileSync } from "node:fs";
import { pathToFileURL } from "node:url";
import { resolve } from "node:path";
import { execFileSync } from "node:child_process";
import assert from "node:assert/strict";

const root = resolve(process.argv[2]);
const git = (...args) => execFileSync("git", args, { cwd:root, encoding:"utf8" }).trim();
assert.equal(git("status","--porcelain"),"");
const revision = git("rev-parse","HEAD");
const require = createRequire(resolve(root,"package.json"));
const { chromium } = require("playwright");
const {serve,open} = await import(pathToFileURL(resolve(root,"e2e/vita-evals/app.mjs")));
const {catalog} = JSON.parse(readFileSync(resolve(root,"src/features/wellness/vita/pilot-catalog.json")));
process.chdir(root);
const server=await serve(false);
let browser;
const views={};
try {
  const origin=server.resolvedUrls.local[0];
  assert.ok((await fetch(origin)).ok);
  browser=await chromium.launch();
  const page=await open(browser,origin,false);
  for(const screen of [...catalog.navigate,"login","onboarding","tests"]){
    if(catalog.navigate.includes(screen)){
      await page.evaluate(s=>window.qa.navigate(s),screen);
      await page.waitForFunction(s=>window.qa.screen===s && document.querySelector('[data-vita-screen="'+s+'"]') &&
        !document.querySelector("[data-vita-loading]"),screen);
    } else {
      await page.evaluate(s=>window.changeFlow(s),screen);
      await page.waitForFunction(s=>window.qaFlow===s && !document.querySelector("[data-vita-screen]"),screen);
    }
    await page.waitForTimeout(screen==="home"?2000:900);
    views[screen]=await page.evaluate(s=>{
      const pilot=new window.qa.VisibleControls(()=>({screen:s,owner:"qa"}));
      return pilot.observe(0);
    },screen);
    assert.ok(views[screen].nodes.length,screen);
    assert.ok(views[screen].nodes.every(n=>n.risk!=="blocked" || ["[restringido]","[contenido externo]"].includes(n.name)));
    if(screen==="com" && revision.startsWith("49c53c48"))
      assert.ok(views[screen].nodes.every(n=>n.dataOnly));
  }
  const body=Object.entries(views).map(([screen,view])=>
    "    "+JSON.stringify(screen)+": "+JSON.stringify(view)).join(",\n");
  const file=new URL("mobile-"+revision.slice(0,8)+".json",import.meta.url);
  writeFileSync(file,'{\n  "revision": "'+revision+'",\n  "views": {\n'+body+"\n  }\n}\n");
} finally {
  await browser?.close();
  await server.close();
}
