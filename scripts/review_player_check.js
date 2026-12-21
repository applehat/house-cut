// Browser check for the review player after the audio merge (Playwright, Edge): the Original / Clean
// switch renders, fits the transport row, toggles, and Clean requests clean=1 clips; the Check mutes
// panel opens and shows its state; no console errors. 390x844 and 1440x900. Saves are blocked.
//   node scripts/review_player_check.js <screenshot dir>   (server on 127.0.0.1:8797; edit base below)
const { chromium } = require('playwright-core');
(async()=>{
  const out=process.argv[2], base='http://127.0.0.1:8797/#review/a7089ff74cc3d09f';
  const b=await chromium.launch({channel:'msedge',headless:true}); let fails=0; const ok=(c,m)=>{console.log((c?'PASS ':'FAIL ')+m); if(!c) fails++;};
  for (const [name,vp,mob] of [['desk',{width:1440,height:900},false],['phone',{width:390,height:844},true]]) {
    const c=await b.newContext({viewport:vp,isMobile:mob,hasTouch:mob});const p=await c.newPage();const errs=[];const clips=[];
    p.on('console',m=>{if(m.type()==='error')errs.push(m.text())});p.on('pageerror',e=>errs.push(String(e)));
    p.on('request',r=>{if(/\/clip\?/.test(r.url()))clips.push(r.url())});
    await p.route('**/api/review/*',r=>r.request().method()==='GET'?r.continue():r.abort());
    await p.goto(base);await p.waitForSelector('#segmentsList .rv-row',{timeout:30000});await p.waitForTimeout(800);
    ok(await p.locator('#tpOrig').isVisible() && await p.locator('#tpClean').isVisible(), name+' Original / Clean switch visible');
    const box=await p.locator('.rv-transport').boundingBox(); const sw=await p.locator('.rv-ocswitch').boundingBox();
    ok(sw.x+sw.width<=box.x+box.width+1 && await p.evaluate(()=>document.documentElement.scrollWidth<=innerWidth), name+' transport fits, no sideways scroll');
    ok(await p.locator('#tpClean').getAttribute('aria-pressed')==='true', name+' Clean is on by default');
    await p.locator('#tpOrig').click(); await p.waitForTimeout(150);
    ok(await p.locator('#tpOrig').getAttribute('aria-pressed')==='true' && !(await p.locator('#tpClean').getAttribute('class')||'').includes('active'), name+' Original switch toggles');
    await p.locator('#tpClean').click(); await p.waitForTimeout(150);
    await p.locator('#tpPlay').click(); await p.waitForTimeout(1500); await p.locator('#tpPlay').click();
    ok(clips.some(u=>/clean=1/.test(u)), name+' clean clip requested ('+clips.length+' clip requests)');
    await p.evaluate(()=>scrollTo(0,0));
    await p.screenshot({path:out+'/merged-'+name+'-player.png'});
    await p.locator('#checkBtn').click(); await p.waitForTimeout(1200);
    ok(await p.locator('#rvCheck').isVisible(), name+' Check mutes panel opens');
    ok((await p.locator('#rvCheckState').innerText()).trim().length>0, name+' Check mutes state: '+(await p.locator('#rvCheckState').innerText()));
    await p.locator('#rvCheck').screenshot({path:out+'/merged-'+name+'-check.png'});
    ok(errs.length===0||errs.every(e=>/ERR_FAILED|ERR_ABORTED/.test(e)), name+' no console errors '+JSON.stringify(errs));
    await c.close();
  }
  await b.close(); console.log(fails?fails+' FAILED':'ALL PASSED'); process.exit(fails?1:0);
})();
