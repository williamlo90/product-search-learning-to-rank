// Interaction checks using the design skill's zero-dependency, installed-browser harness.
import { pathToFileURL } from 'node:url';
import { join } from 'node:path';
const harness = process.env.TASTE_CDP_MODULE || join(process.env.USERPROFILE || process.env.HOME, '.codex/skills/agency-taste/scripts/lib/cdp.mjs');
const { Browser, sleep } = await import(pathToFileURL(harness).href);
import { mkdirSync, writeFileSync } from 'node:fs';
import assert from 'node:assert/strict';
const out = 'data/step-9/browser'; mkdirSync(out,{recursive:true});
const browser = await Browser.launch();
const checks = [];
const check = (name, value) => { assert.ok(value,name); checks.push(name); };
async function until(page, expression) { for(let i=0;i<150;i++) { if(await page.eval(expression)) return; await sleep(100); } throw new Error('Timed out: '+expression); }
async function enter(page, text) {
  await page.eval(() => { const input=document.querySelector('#query');input.value='';input.focus(); });
  await page.send('Input.insertText',{text});
  await page.send('Input.dispatchKeyEvent',{type:'keyDown',key:'Enter',code:'Enter',windowsVirtualKeyCode:13,text:'\r',unmodifiedText:'\r'});
  await page.send('Input.dispatchKeyEvent',{type:'keyUp',key:'Enter',code:'Enter',windowsVirtualKeyCode:13});
}
try {
  const page=await browser.newPage({width:1440,height:1000});
  await page.goto('http://127.0.0.1:8761');
  await until(page,"document.querySelector('#results').getAttribute('aria-busy')==='false' && document.querySelector('#bm25-list').children.length===5");
  check('desktop_same_five_visible',await page.eval(()=>document.querySelector('#reranker-list').children.length===5));
  check('semantic_search_label_status',await page.eval(()=>!!document.querySelector('search form label[for=query]') && document.querySelector('#status').getAttribute('role')==='status'));
  check('three_saved_failure_examples',await page.eval(()=>document.querySelectorAll('#examples button').length===3));
  await page.screenshot({path:`${out}/desktop.png`,format:'png',fullPage:true});
  await enter(page,'running shoes');
  await until(page,"document.querySelector('#results-title').textContent.includes('running shoes') && document.querySelector('#results').getAttribute('aria-busy')==='false'");
  check('native_enter_submits',true);
  await page.send('Input.dispatchKeyEvent',{type:'keyDown',key:'Tab',code:'Tab',windowsVirtualKeyCode:9});
  await page.send('Input.dispatchKeyEvent',{type:'keyUp',key:'Tab',code:'Tab',windowsVirtualKeyCode:9});
  check('keyboard_focus_visible',await page.eval(()=>document.activeElement.id==='submit' && getComputedStyle(document.activeElement).outlineStyle!=='none'));
  await page.eval(()=>document.querySelector('#show-all').click());
  check('show_all_same_fifty',await page.eval(()=>document.querySelector('#bm25-list').children.length===50 && document.querySelector('#reranker-list').children.length===50));
  await page.eval(()=>document.querySelector('#examples button').click());
  await until(page,"document.querySelector('#status').textContent.includes('No catalog matches')");
  check('empty_both_panels',await page.eval(()=>!document.querySelector('#bm25-empty').hidden && !document.querySelector('#reranker-empty').hidden && document.querySelector('#bm25-list').children.length===0));
  await page.eval(()=>document.querySelectorAll('#examples button')[2].click());
  await until(page,"document.querySelector('#case-note').textContent.includes('rank 14')");
  check('auditable_regression_note',await page.eval(()=>document.querySelector('#case-note').textContent.includes('B07GVHSSWR')));
  await page.send('Network.enable');
  await page.send('Network.emulateNetworkConditions',{offline:false,latency:1000,downloadThroughput:-1,uploadThroughput:-1});
  await enter(page,'coffee maker');
  await until(page,"document.querySelector('#results').getAttribute('aria-busy')==='true'");
  check('loading_busy_disabled_live',await page.eval(()=>document.querySelector('#submit').disabled && document.querySelector('#status').textContent.startsWith('Searching')));
  await page.screenshot({path:`${out}/loading.png`,format:'png'});
  await until(page,"document.querySelector('#results').getAttribute('aria-busy')==='false'");
  await page.send('Network.emulateNetworkConditions',{offline:true,latency:0,downloadThroughput:-1,uploadThroughput:-1});
  await enter(page,'offline query');
  await until(page,"!document.querySelector('#error').hidden");
  check('network_error_preserves_query_and_results',await page.eval(()=>document.querySelector('#query').value==='offline query' && document.querySelector('#results-title').textContent.includes('coffee maker') && document.activeElement.id==='query' && !document.querySelector('#query').hasAttribute('aria-invalid')));
  await page.screenshot({path:`${out}/error.png`,format:'png'});
  await page.send('Network.emulateNetworkConditions',{offline:false,latency:0,downloadThroughput:-1,uploadThroughput:-1});
  await enter(page,'wireless headphones');
  await until(page,"document.querySelector('#results-title').textContent.includes('wireless headphones') && document.querySelector('#results').getAttribute('aria-busy')==='false'");
  check('network_recovery',await page.eval(()=>document.querySelector('#error').hidden));
  await enter(page,Array(33).fill('term').join(' '));
  await until(page,"!document.querySelector('#error').hidden");
  check('server_validation_accessible',await page.eval(()=>document.querySelector('#error').textContent.includes('32') && document.querySelector('#query').getAttribute('aria-invalid')==='true'));
  await enter(page,'<img src=x onerror=window.injected=true>');
  await until(page,"document.querySelector('#results').getAttribute('aria-busy')==='false'");
  check('query_rendered_as_text',await page.eval(()=>!window.injected && document.querySelector('#results-title').textContent.includes('<img')));
  for(const width of [768,390,375]) {
    await page.setViewport({width,height:width===768?1024:844,mobile:width<700});
    await enter(page,'wireless headphones');
    await until(page,"document.querySelector('#results-title').textContent.includes('wireless headphones') && document.querySelector('#results').getAttribute('aria-busy')==='false'");
    check(`no_horizontal_overflow_${width}`,await page.eval(()=>document.documentElement.scrollWidth<=innerWidth));
    if(width<700) {
      check(`one_mobile_panel_${width}`,await page.eval(()=>getComputedStyle(document.querySelector('.bm25')).display==='none' && getComputedStyle(document.querySelector('.reranker')).display!=='none'));
      check(`first_product_in_fold_${width}`,await page.eval(()=>document.querySelector('#reranker-list .product-title').getBoundingClientRect().top < innerHeight*.65));
      await page.eval(()=>document.querySelector('input[value=bm25]').click());
      check(`mobile_switch_${width}`,await page.eval(()=>getComputedStyle(document.querySelector('.reranker')).display==='none' && getComputedStyle(document.querySelector('.bm25')).display!=='none'));
      await page.eval(()=>document.querySelector('input[value=reranker]').click());
    }
    await page.screenshot({path:`${out}/width-${width}.png`,format:'png',fullPage:true});
  }
  check('no_javascript_exceptions',page.consoleErrors.length===0);
  const report={passed:checks.length,checks,console_errors:page.consoleErrors,browser:'Installed Chromium browser via design skill CDP harness',note:'Network failure and latency are browser-emulated. Catalog/model responses are real. Native Enter checked; no OS IME installed or exercised.',font:'Bundled local Geist with SIL OFL. No font download.'};
  writeFileSync(`${out}/report.json`,JSON.stringify(report,null,2)+'\n');
  console.log(JSON.stringify(report,null,2));
} finally { await browser.close(); }
