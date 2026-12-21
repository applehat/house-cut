// Browser check for the review screen (Playwright, Edge). Not part of the unit tests: it needs a
// running server with a real review that has language, nudity and sex-scene items.
//
//   npm install playwright-core   (in any folder; run this script from there or set NODE_PATH)
//   node scripts/review_ui_check.js <screenshot dir> <port> <video id> [tag]
//
// Asserts at 390x844 and 1440x900: every filter chip's count equals the rows it shows (also with a
// word tier picked and with "Unreviewed only"), Language-only sub-filters never appear for other
// kinds, the Sex scenes chip shows all its rows without another click, a thumbnail opens a popup
// that is not full screen, leaves window.scrollY and the list as they were, has no action buttons
// and closes on Esc / tap outside, and there are no console errors. Saves are blocked, so the
// review file is never written. Exit code 1 on any failure.
const { chromium } = require('playwright-core');
(async()=>{
  const out=process.argv[2], port=process.argv[3]||'8797', vid=process.argv[4]||'a7089ff74cc3d09f', tag=process.argv[5]||'after';
  const base='http://127.0.0.1:'+port+'/#review/'+vid;
  const b=await chromium.launch({channel:'msedge',headless:true});
  let fails=0; const ok=(c,m)=>{console.log((c?'PASS ':'FAIL ')+m); if(!c) fails++;};
  for (const [name,vp,mob] of [['desk',{width:1440,height:900},false],['phone',{width:390,height:844},true]]) {
    const c=await b.newContext({viewport:vp,isMobile:mob,hasTouch:mob});const p=await c.newPage();const errs=[];
    p.on('console',m=>{if(m.type()==='error')errs.push(m.text())});p.on('pageerror',e=>errs.push(String(e)));
    // never let the check save anything
    let aborted=0; await p.route('**/api/review/*',r=>{ if (r.request().method()==='GET') return r.continue(); aborted++; return r.abort(); });
    await p.goto(base);await p.waitForSelector('#segmentsList .rv-row',{timeout:30000});await p.waitForTimeout(1200);
    await p.evaluate(()=>{const f=document.querySelector('.rv-listcard'),pin=document.querySelector('.rv-pin');const stacked=matchMedia('(max-width: 980px)').matches;scrollTo(0,f.getBoundingClientRect().top+scrollY-(stacked?pin.getBoundingClientRect().height+8:70))});await p.waitForTimeout(300);
    await p.screenshot({path:out+'/'+tag+'-'+name+'-filters.png'});
    const rows=()=>p.locator('#segmentsList .rv-row').count();
    const chipN=async(l)=>Number(await l.locator('.n').innerText());
    // every chip of every level: count = rows after clicking it
    const cats=await p.locator('#rvChipsCat .chip').all();
    for (let i=0;i<cats.length;i++) {
      const ch=p.locator('#rvChipsCat .chip').nth(i), lbl=(await ch.innerText()).replace(/\s+/g,' ');
      const n=await chipN(ch); await ch.click(); await p.waitForTimeout(150);
      ok(n===await rows(), name+' kind chip "'+lbl+'" count '+n+' = rows '+await rows());
      for (const g of ['#rvChipsTier','#rvChipsStr']) {
        const k=await p.locator(g+' .chip').count();
        for (let j=0;j<k;j++) {
          const sc=p.locator(g+' .chip').nth(j), sl=(await sc.innerText()).replace(/\s+/g,' ');
          const m=await chipN(sc); await sc.click(); await p.waitForTimeout(120);
          ok(m===await rows(), name+'   sub chip '+lbl+' > "'+sl+'" count '+m+' = rows '+await rows());
        }
        if (k) { await p.locator(g+' .chip').first().click(); await p.waitForTimeout(100); }
      }
      const txt=(await p.locator('#rvChipsCat').innerText()).toLowerCase(), sub=(await p.locator('#rvChipsSub').innerText()).toLowerCase();
      if (!/language/.test(lbl.toLowerCase())) ok(!/strong|moderate|blasphemy|mild|by word/.test(sub) || !(await p.locator('#rvChipsSub').isVisible()), name+'   no word tiers / by-word under '+lbl);
    }
    // kind chip counts stay right while a word tier is picked, and with "Unreviewed only"
    const kindsAgain=async(why)=>{ const n=await p.locator('#rvChipsCat .chip').count();
      for (let i=0;i<n;i++){ const ch=p.locator('#rvChipsCat .chip').nth(i); const lbl=(await ch.innerText()).replace(/\s+/g,' '); const m=await chipN(ch);
        await ch.click(); await p.waitForTimeout(120); ok(m===await rows(), name+' ('+why+') kind chip "'+lbl+'" count '+m+' = rows '+await rows());
        await p.locator('#rvChipsCat .chip[data-cat="profanity"]').click(); await p.locator('#rvChipsTier .chip[data-tier="blasphemy"]').click(); await p.waitForTimeout(100); } };
    await p.locator('#rvChipsCat .chip[data-cat="profanity"]').click(); await p.locator('#rvChipsTier .chip[data-tier="blasphemy"]').click();
    await kindsAgain('blasphemy picked');
    await p.locator('#rvChipsCat .chip[data-cat="nudity"]').click(); await p.waitForTimeout(100);
    await p.locator('#segmentsList .rv-row .rv-chk').nth(0).click(); await p.locator('#segmentsList .rv-row .rv-chk').nth(1).click();
    await p.locator('#rvUnrevChip').click(); await p.waitForTimeout(150);
    await kindsAgain('unreviewed only');
    for (const s of ['likely','less']) { const ch=p.locator('#rvChipsStr .chip[data-str="'+s+'"]'); await p.locator('#rvChipsCat .chip[data-cat="nudity"]').click();
      if (await ch.count()) { const m=await chipN(ch); await ch.click(); await p.waitForTimeout(120); ok(m===await rows(), name+' (unreviewed only) nudity > '+s+' count '+m+' = rows '+await rows()); } }
    // Sex scenes: both rows, no extra click
    await p.goto('about:blank'); await p.goto(base);await p.waitForSelector('#segmentsList .rv-row',{timeout:30000});
    const sx=p.locator('#rvChipsCat .chip[data-cat="sex scene"]'); const sn=await chipN(sx); await sx.click(); await p.waitForTimeout(300);
    ok(sn===2 && await rows()===2, name+' Sex scenes chip says '+sn+' and shows '+await rows()+' rows');
    await p.evaluate(()=>{const f=document.querySelector('.rv-listcard'),pin=document.querySelector('.rv-pin');const stacked=matchMedia('(max-width: 980px)').matches;scrollTo(0,f.getBoundingClientRect().top+scrollY-(stacked?pin.getBoundingClientRect().height+8:70))});await p.waitForTimeout(300);
    await p.screenshot({path:out+'/'+tag+'-'+name+'-sex.png'});
    // thumbnail popup
    await p.locator('#rvChipsCat .chip[data-cat="nudity"]').click(); await p.waitForTimeout(500);
    const th=p.locator('#segmentsList .rv-thumb').nth(6); await th.scrollIntoViewIfNeeded(); await p.waitForTimeout(400);
    const y0=await p.evaluate(()=>scrollY);
    if (mob) await th.tap(); else await th.click();
    await p.waitForFunction(()=>{const i=document.getElementById('rvPopImg');return i&&i.complete&&i.naturalWidth>0},null,{timeout:60000}).catch(()=>{});
    await p.waitForTimeout(300);
    const y1=await p.evaluate(()=>scrollY);
    ok(y0===y1, name+' scrollY unchanged after thumbnail click ('+y0+' -> '+y1+')');
    ok(await p.locator('#segmentsList').isVisible(), name+' list still visible with popup open');
    const box=await p.locator('.rv-pop-box').boundingBox();
    ok(box && (box.width<vp.width || box.height<vp.height), name+' popup is not full screen ('+(box&&Math.round(box.width))+'x'+(box&&Math.round(box.height))+')');
    ok(await p.locator('.rv-pop button[data-a]').count()===0, name+' popup has no action buttons');
    await p.screenshot({path:out+'/'+tag+'-'+name+'-thumb.png'});
    if (mob) await p.mouse.click(5,5); else await p.keyboard.press('Escape');
    await p.waitForTimeout(200);
    ok(!(await p.locator('.rv-pop').isVisible()), name+' popup closes ('+(mob?'tap outside':'Esc')+')');
    ok(await p.evaluate(()=>scrollY)===y0, name+' scrollY unchanged after closing');
    const real=errs.filter(e=>!(aborted&&/ERR_FAILED/.test(e))); ok(real.length===0, name+' no console errors '+JSON.stringify(real)+' (saves blocked on purpose: '+aborted+')');
    await c.close();
  }
  await b.close();
  console.log(fails?fails+' FAILED':'ALL PASSED'); process.exit(fails?1:0);
})();
