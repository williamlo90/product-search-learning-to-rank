// Real installed-browser native Enter/mobile workflow; unchanged accepted UI.
import { pathToFileURL } from 'node:url';
import { join } from 'node:path';
import { readFileSync, writeFileSync, mkdirSync } from 'node:fs';
import { createHash } from 'node:crypto';
import assert from 'node:assert/strict';
const harness=process.env.TASTE_CDP_MODULE || join(process.env.USERPROFILE || process.env.HOME,'.codex/skills/agency-taste/scripts/lib/cdp.mjs');
const { Browser, sleep }=await import(pathToFileURL(harness).href);
const plan=JSON.parse(readFileSync('step-11/deployment-plan.json','utf8'));
const out='data/step-11/browser';mkdirSync(out,{recursive:true});
const checks=[],browser=await Browser.launch(),screens=[];
const check=(name,value)=>{assert.ok(value,name);checks.push(name);};
async function until(page,expression){for(let i=0;i<120;i++){if(await page.eval(expression))return;await sleep(100);}throw Error('Timed out: '+expression);}
try {
  for(const [role,endpoint] of Object.entries(plan.roles)) {
    const page=await browser.newPage({width:390,height:844,mobile:true});
    await page.goto(endpoint.url);
    await until(page,"document.querySelector('#results').getAttribute('aria-busy')==='false' && document.querySelector('#reranker-list').children.length===5");
    await page.eval(()=>{const input=document.querySelector('#query');input.value='';input.focus();});
    await page.send('Input.insertText',{text:'running shoes'});
    await page.send('Input.dispatchKeyEvent',{type:'keyDown',key:'Enter',code:'Enter',windowsVirtualKeyCode:13,text:'\r',unmodifiedText:'\r'});
    await page.send('Input.dispatchKeyEvent',{type:'keyUp',key:'Enter',code:'Enter',windowsVirtualKeyCode:13});
    await until(page,"document.querySelector('#results-title').textContent.includes('running shoes') && document.querySelector('#results').getAttribute('aria-busy')==='false'");
    check(role+'_native_enter_real_results',await page.eval(()=>document.querySelector('#bm25-list').children.length===5 && document.querySelector('#reranker-list').children.length===5));
    check(role+'_no_mobile_overflow',await page.eval(()=>document.documentElement.scrollWidth<=innerWidth));
    await page.eval(()=>document.querySelector('input[value=bm25]').click());
    check(role+'_mobile_bm25_view',await page.eval(()=>getComputedStyle(document.querySelector('.bm25')).display!=='none' && getComputedStyle(document.querySelector('.reranker')).display==='none'));
    await page.eval(()=>document.querySelector('input[value=reranker]').click());
    check(role+'_mobile_reranker_view',await page.eval(()=>getComputedStyle(document.querySelector('.reranker')).display!=='none' && getComputedStyle(document.querySelector('.bm25')).display==='none'));
    await page.screenshot({path:`${out}/${role}-mobile.png`,format:'png',fullPage:true});screens.push(`${role}-mobile.png`);
    await page.setViewport({width:1440,height:1000,mobile:false});
    check(role+'_desktop_both_modes_visible',await page.eval(()=>getComputedStyle(document.querySelector('.bm25')).display!=='none' && getComputedStyle(document.querySelector('.reranker')).display!=='none'));
    await page.screenshot({path:`${out}/${role}-desktop.png`,format:'png',fullPage:true});screens.push(`${role}-desktop.png`);
    check(role+'_no_javascript_exceptions',page.consoleErrors.length===0);
  }
  const source='step-11/verify_browser.mjs';
  writeFileSync(`${out}/report.json`,JSON.stringify({passed:checks.length,checks,screenshots:screens,plan_sha256:createHash('sha256').update(readFileSync('step-11/deployment-plan.json')).digest('hex'),source_sha256:{[source]:createHash('sha256').update(readFileSync(source)).digest('hex')},scope:'Actual installed Chromium browser at both local endpoint roles; native Enter and mobile views, no UI redesign or OS IME exercise.'},null,2)+'\n');
  console.log('Browser checks passed:',checks.length);
}finally{await browser.close();}
