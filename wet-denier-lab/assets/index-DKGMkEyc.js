import{n as e,r as t,t as n}from"./react-Br0ptrPz.js";import{A as r,B as i,C as a,D as o,E as s,F as c,H as l,I as u,L as d,M as f,N as p,O as m,P as h,R as g,S as _,T as v,U as y,V as b,_ as x,a as S,b as C,c as w,d as T,f as E,g as D,h as O,i as k,j as A,k as j,l as M,m as ee,o as te,p as ne,r as N,s as P,t as F,u as I,v as re,w as ie,x as ae,y as oe,z as se}from"./three-C_-SRPbV.js";(function(){let e=document.createElement(`link`).relList;if(e&&e.supports&&e.supports(`modulepreload`))return;for(let e of document.querySelectorAll(`link[rel="modulepreload"]`))n(e);new MutationObserver(e=>{for(let t of e)if(t.type===`childList`)for(let e of t.addedNodes)e.tagName===`LINK`&&e.rel===`modulepreload`&&n(e)}).observe(document,{childList:!0,subtree:!0});function t(e){let t={};return e.integrity&&(t.integrity=e.integrity),e.referrerPolicy&&(t.referrerPolicy=e.referrerPolicy),t.credentials=e.crossOrigin===`use-credentials`?`include`:e.crossOrigin===`anonymous`?`omit`:`same-origin`,t}function n(e){if(e.ep)return;e.ep=!0;let n=t(e);fetch(e.href,n)}})();var L=t(),ce=e(),le=[{id:`zh-CN`,name:`简体中文`},{id:`en-US`,name:`English`}],ue=`zh-CN`,R=`en-US`;function de(e){for(let t of e){let e=t.toLowerCase().split(/[-_]/)[0],n=le.find(({id:t})=>t.toLowerCase().split(`-`)[0]===e);if(n)return n.id}return R}var fe=()=>navigator.languages?.length?navigator.languages:[navigator.language].filter(Boolean);function pe(e){let t=e,n=new Set;return{get:()=>t,set(e){let r=typeof e==`function`?e(t):e;t={...t,...r};for(let e of n)e()},subscribe(e){return n.add(e),()=>n.delete(e)}}}var z=pe({locale:ue,mode:`water`,hint:{key:`hint.start`,hidden:!1},panels:{mat:!1,scene:!1,about:!1},rain:!1,rainLabel:`scene.studio.rain`,slow:!1,soundOn:!0,photo:{open:!1,src:null,tip:`photo.tip.mobile`,saveHidden:!1},copyBox:null,bootError:null,wardrobe:{tab:`pose`,spec:null,pose:``,target:-1,solo:!1},scenes:{scene:`studio`,backdrop:`lilac`}}),me={ink:{dye:`#141318`,shade:[.62,.6,.72],through:.1,sheen:`#b8b2cf`,sheenAmt:.26,outline:`#141218`,stripe:1},smoke:{dye:`#6c7381`,shade:[.6,.65,.78],through:.14,sheen:`#e9eff9`,sheenAmt:.36,outline:`#353a44`,stripe:.9},ivory:{dye:`#f4f1f3`,shade:[.84,.8,.92],through:0,sheen:`#ffffff`,sheenAmt:.22,outline:`#9b90a3`,stripe:.4},nude:{dye:`#dba585`,shade:[.82,.62,.5],through:.42,sheen:`#fff3e9`,sheenAmt:.34,outline:`#8a5a44`,stripe:.8},coffee:{dye:`#5a3a2c`,shade:[.7,.58,.56],through:.3,sheen:`#e8cdbb`,sheenAmt:.3,outline:`#2e1c15`,stripe:.95},wine:{dye:`#6e1b2e`,shade:[.66,.52,.66],through:.26,sheen:`#f0b9c4`,sheenAmt:.3,outline:`#360c16`,stripe:.95},sakura:{dye:`#f3b3c6`,shade:[.86,.7,.8],through:.3,sheen:`#fff0f4`,sheenAmt:.3,outline:`#a8627a`,stripe:.6},taro:{dye:`#b49ad6`,shade:[.76,.7,.9],through:.24,sheen:`#f3ecff`,sheenAmt:.32,outline:`#62508a`,stripe:.7},mist:{dye:`#8fb4de`,shade:[.7,.76,.92],through:.2,sheen:`#eef6ff`,sheenAmt:.32,outline:`#44628c`,stripe:.7},navy:{dye:`#1f2a4d`,shade:[.6,.62,.8],through:.14,sheen:`#b9c4ea`,sheenAmt:.28,outline:`#10162b`,stripe:1},forest:{dye:`#254a3c`,shade:[.6,.7,.7],through:.18,sheen:`#c2e3d4`,sheenAmt:.28,outline:`#11261e`,stripe:.95},cherry:{dye:`#c22a3a`,shade:[.72,.52,.6],through:.3,sheen:`#ffd0d4`,sheenAmt:.3,outline:`#5e0f18`,stripe:.85}},he=[`ink`,`smoke`,`ivory`,`nude`,`coffee`,`wine`,`cherry`,`sakura`,`taro`,`mist`,`navy`,`forest`],ge=e=>{let t=parseInt(e.slice(1),16);return[(t>>16)/255,(t>>8&255)/255,(t&255)/255]},_e=e=>`#`+e.map(e=>Math.round(Math.min(1,Math.max(0,e))*255).toString(16).padStart(2,`0`)).join(``),ve=(e,t,n)=>e.map((e,r)=>e+(t[r]-e)*n);function ye(e){let t=ge(e),n=Math.max(...t),r=Math.min(...t),i=t[0]*.2126+t[1]*.7152+t[2]*.0722,a=n>.001?(n-r)/n:0,o=t.map(e=>n>.001?e/n:1);return{dye:e,shade:ve(ve([.62,.6,.72],[.84,.8,.92],i),o.map(e=>.5+e*.38),a*.55),through:.08+a*.34*(1-i*.45),sheen:_e(ve(t,[1,1,1],.78)),sheenAmt:.24+(1-Math.abs(i*2-1))*.1,outline:_e(ve(t.map(e=>e*.45),[.08,.07,.09],i<.15?.6:0)),stripe:1-i*.6}}var be=e=>me[e]||ye(e);function xe(e){let t=ge(be(e).dye);return t[0]*.2126+t[1]*.7152+t[2]*.0722>.72?`#f29bb4`:`#f6f3f4`}var Se={bare:{cuffY:-1,band:0,bare:!0},ankle:{cuffY:.132,band:.022},crew:{cuffY:.285,band:.034},knee:{cuffY:.425,band:.04},over:{cuffY:.545,band:.05},thigh:{cuffY:.7,band:.05},tights:{cuffY:.7,band:.05,tights:!0}},Ce=[`bare`,`ankle`,`crew`,`knee`,`over`,`thigh`,`tights`],we={plain:{id:0},lace:{id:1},stripes:{id:2},rib:{id:3},bow:{id:0,bow:!0}},Te=[`lace`,`plain`,`stripes`,`rib`,`bow`],Ee={sheer:{gloss:1,sheen:1,sheenPow:2,wetClear:.66,wetDark:.45,shine:0,pearl:0,knit:.55,knitScale:1,rib:0,minDenier:0,print:0,water:{soak:1,wick:1,take:1,bead:1,slip:1}},matte:{gloss:.25,sheen:.8,sheenPow:2,wetClear:.66,wetDark:.45,shine:0,pearl:0,knit:.55,knitScale:1,rib:0,minDenier:0,print:0,water:{soak:1,wick:1,take:1,bead:1,slip:1}},gloss:{gloss:2.2,sheen:1.5,sheenPow:2.4,wetClear:.6,wetDark:.38,shine:.2,pearl:0,knit:.35,knitScale:1,rib:0,minDenier:0,print:0,water:{soak:.6,wick:.8,take:.8,bead:1.5,slip:1.35,shed:.06}},pearl:{gloss:1.4,sheen:1.3,sheenPow:2,wetClear:.62,wetDark:.4,shine:.06,pearl:1,knit:.45,knitScale:1,rib:0,minDenier:0,print:0,water:{soak:.9,wick:1,take:1,bead:1.1,slip:1}},velvet:{gloss:.03,sheen:.55,sheenPow:1.9,wetClear:.1,wetDark:.6,shine:0,pearl:0,knit:.18,knitScale:1,rib:0,minDenier:230,print:1,water:{soak:2.8,wick:1.5,take:1.4,bead:.2,slip:.8}},cotton:{gloss:0,sheen:.5,sheenPow:2,wetClear:.2,wetDark:.5,shine:0,pearl:0,knit:1,knitScale:.42,rib:1,minDenier:330,print:1,water:{soak:3.2,wick:2.6,take:1.5,bead:.16,slip:.6}},latex:{gloss:.7,sheen:0,sheenPow:3,wetClear:0,wetDark:0,shine:1,pearl:0,knit:0,knitScale:1,rib:0,minDenier:900,print:1,water:{soak:0,wick:0,take:0,bead:2.6,slip:2.2,shed:.55}}},De=[`sheer`,`matte`,`gloss`,`pearl`,`velvet`,`cotton`,`latex`],Oe=e=>e.minDenier===0,B={soak:.15,wick:.2,take:.2,bead:1.6,slip:1.4,shed:.25},ke=[15,40,70,120],Ae={none:{id:0},dots:{id:1},argyle:{id:2},net:{id:3},hoops:{id:4},pins:{id:5},seam:{id:6},hearts:{id:7},stars:{id:8},lace:{id:9},fade:{id:10},paws:{id:11}},je=[`none`,`dots`,`argyle`,`net`,`hoops`,`pins`,`seam`,`hearts`,`stars`,`paws`,`lace`,`fade`],Me={none:{id:0},hearts:{id:1},stars:{id:2},paws:{id:3},words:{id:4}},Ne=[`none`,`hearts`,`stars`,`paws`,`words`],Pe={length:`thigh`,cuff:`lace`,garter:!1,toe:!0,material:`sheer`,denier:40,pattern:`none`,color:`ink`,secret:`none`,wetColor:null},Fe=e=>({...Pe,...e}),Ie=[{id:`classicBlack`,both:{length:`thigh`,cuff:`lace`,material:`sheer`,denier:40,color:`ink`}},{id:`glossyNude`,both:{length:`tights`,material:`gloss`,denier:15,color:`nude`}},{id:`whiteOverKnee`,both:{length:`over`,cuff:`plain`,material:`velvet`,denier:70,color:`ivory`}},{id:`blueStripes`,both:{length:`over`,cuff:`plain`,material:`cotton`,pattern:`hoops`,color:`mist`}},{id:`schoolKnee`,both:{length:`knee`,cuff:`stripes`,material:`cotton`,color:`navy`}},{id:`garterNet`,both:{length:`thigh`,cuff:`lace`,garter:!0,material:`sheer`,denier:40,pattern:`net`,color:`ink`}},{id:`sakuraHearts`,both:{length:`thigh`,cuff:`bow`,material:`sheer`,denier:15,pattern:`hearts`,color:`sakura`}},{id:`retroSeam`,both:{length:`thigh`,cuff:`plain`,garter:!0,material:`sheer`,denier:15,pattern:`seam`,color:`coffee`}},{id:`mismatched`,legs:[{length:`thigh`,cuff:`lace`,material:`sheer`,denier:40,color:`ink`},{length:`thigh`,cuff:`lace`,material:`sheer`,denier:40,color:`ivory`}]},{id:`latexHigh`,both:{length:`thigh`,cuff:`plain`,material:`latex`,color:`wine`}},{id:`wetReveal`,both:{length:`thigh`,cuff:`plain`,material:`velvet`,denier:70,color:`ivory`,secret:`hearts`}},{id:`wetColor`,both:{length:`over`,cuff:`rib`,material:`cotton`,color:`ivory`,wetColor:`sakura`}}];function Le(e=Math.random){let t=t=>t[Math.floor(e()*t.length)],n=t([`sheer`,`sheer`,`sheer`,`matte`,`gloss`,`pearl`,`velvet`,`cotton`,`latex`]),r=Ee[n].minDenier>0,i=t(r&&n===`cotton`?[`ankle`,`crew`,`knee`,`over`,`thigh`]:[`knee`,`over`,`thigh`,`thigh`,`tights`]),a=t(r?[`none`,`none`,`hoops`,`dots`,`hearts`,`stars`,`paws`]:[`none`,`none`,`none`,`dots`,`argyle`,`net`,`pins`,`seam`,`hearts`,`stars`,`lace`,`fade`]);return Fe({length:i,cuff:i===`tights`?`plain`:t(n===`cotton`?[`plain`,`stripes`,`rib`,`rib`]:[`lace`,`lace`,`plain`,`bow`]),material:n,pattern:a,color:t(he),denier:t(ke),garter:i===`thigh`&&!r&&e()<.25,secret:e()<.15?t([`hearts`,`stars`,`paws`,`words`]):`none`,wetColor:e()<.1?t([`sakura`,`mist`,`taro`]):null})}var V={canvas:void 0,isMobile:void 0,reducedMotionQuery:void 0,renderer:void 0,camera:void 0,sound:void 0,wideQuery:void 0,roomyQuery:void 0,finePointerQuery:void 0,sheetZoom:0,sheetZoomGoal:0,insetShift:0,insetShiftGoal:0,sceneTarget:void 0,stage:void 0,legModel:void 0,rig:void 0,surface:void 0,wetmap:void 0,water:void 0,resolutionScale:1,previewBackup:null,targetFlash:{leg:-1,until:0},sceneSwapId:0,autoRain:!1,dryTimer:0,pour:null,pinch:null,hintTimer:0,uiBound:!1,thumbCamera:void 0,thumbTarget:null,thumbReadTarget:null,thumbPixels:null,photoRequested:!1,lastTime:void 0,shakeTime:0,oddFrame:!1,wetmapDt:0,frameCount:0,lastFrameTime:0,idle:!1,captureRequest:null},Re=e=>document.querySelector(e),ze=new URL(`legs-Bbrvx48O.glb`,import.meta.url).href,Be={single:{solo:!0,legs:[{x:0},{x:.092,yaw:6}]},together:{legs:[{x:.089,yaw:7,roll:-1.2},{x:.089,yaw:4,roll:-1,pitch:-1.5,knee:3}]},step:{legs:[{x:.084,z:.012,yaw:15,roll:-4.2,pitch:-8,knee:6},{x:.092,z:-.012,yaw:8,roll:-.5,pitch:2.5}]},crossed:{legs:[{x:.1,yaw:12,roll:-16,pitch:-15,knee:12},{x:.1,yaw:5,roll:-6,pitch:3}]},tiptoe:{legs:[{x:.09,yaw:7,roll:-1,heel:38},{x:.09,yaw:5,roll:-1,pitch:-2,knee:5,heel:33}]},point:{legs:[{x:.087,yaw:13,roll:-4,pitch:-17,ankle:34,toe:-24,reach:!0},{x:.092,yaw:8}]},pigeon:{legs:[{x:.094,yaw:-20,roll:4.5,pitch:-9,knee:15},{x:.095,yaw:-17,roll:4.2,pitch:-7.5,knee:12}]}},Ve=[`single`,`together`,`step`,`crossed`,`tiptoe`,`point`,`pigeon`],He=`step`,H={mode:`water`,slow:!1,rain:!1,splashes:0,scene:`studio`,backdrop:`lilac`},U={legs:[Fe({}),Fe({})],target:-1};function Ue(e,t=3200){z.set({hint:{key:e,hidden:!1}}),clearTimeout(V.hintTimer),t&&(V.hintTimer=setTimeout(We,t))}function We(){z.set(e=>({hint:{...e.hint,hidden:!0}}))}function Ge(e,t=!0){H.mode=e,document.body.classList.toggle(`view-mode`,e===`view`),z.set({mode:e}),V.canvas.style.cursor=e===`view`?`grab`:`crosshair`,t&&Ue(e===`view`?`hint.viewMode`:`hint.splashMode`)}function Ke(){if(!V.uiBound)return;let e=V.rig.solo,t=U.legs[+(U.target===1&&!e)];z.set(n=>({wardrobe:{...n.wardrobe,spec:{length:t.length,cuff:t.cuff,garter:t.garter,toe:t.toe,color:t.color,material:t.material,denier:t.denier,pattern:t.pattern,secret:t.secret,wetColor:t.wetColor},pose:V.rig.name,target:U.target,solo:e}}))}function qe(){V.uiBound&&z.set({scenes:{scene:H.scene,backdrop:H.backdrop}})}function Je(e){z.set(t=>({wardrobe:{...t.wardrobe,tab:e}})),Qn()}var Ye=[`studio`,`bath`,`street`,`pool`],Xe={studio:{id:0,light:{key:`#fffaf4`,rim:`#d8e4ff`,fillTop:[1,.99,1],fillBottom:[.8,.76,.86],room:[1,1,1],rim2:`#000000`,rim2Dir:[0,0,1],envLo:[.55,.53,.62],envHi:[1.5,1.48,1.55],envA:[0,0,0],envADir:[0,1,0],envB:[0,0,0],envBDir:[0,1,0],caustic:0},floor:{shadow:`#b7a6c4`,mark:`#b7a6c4`,markAmt:.5,mirror:0},water:{envLo:[.2,.19,.25],envHi:[1.45,1.43,1.5],rain:[.42,.5,.66,.42]},fade:`#efe9f1`},bath:{id:1,light:{key:`#fff3e2`,rim:`#e6f2ff`,fillTop:[1,.985,.96],fillBottom:[.84,.82,.86],room:[1,1,1],rim2:`#000000`,rim2Dir:[0,0,1],envLo:[.62,.66,.7],envHi:[1.45,1.42,1.36],envA:[0,0,0],envADir:[0,1,0],envB:[0,0,0],envBDir:[0,1,0],caustic:0},floor:{shadow:`#8f97a8`,mark:`#9aa3b2`,markAmt:.42,mirror:.62,mirrorFall:1,puddleLight:.6},water:{envLo:[.3,.32,.36],envHi:[1.45,1.42,1.36],rain:[.52,.6,.7,.36]},fade:`#eef1f2`},street:{id:2,rainOn:!0,dark:!0,light:{key:`#f1f0ff`,rim:`#ff5aa8`,fillTop:[.94,.92,1],fillBottom:[.8,.74,.93],room:[.6,.6,.68],rim2:`#3fd6ff`,rim2Dir:[.72,.18,-.67],envLo:[.16,.14,.26],envHi:[.62,.6,.86],envA:[2.6,.55,1.35],envADir:[-.8,.22,-.55],envB:[.35,1.9,2.5],envBDir:[.78,.2,-.59],caustic:0},floor:{shadow:`#04040a`,mark:`#8c8fa6`,markAmt:.3,mirror:.85,mirrorFall:1.3,puddleLight:.22},water:{envLo:[.1,.09,.18],envHi:[.85,.8,1.15],rain:[.78,.84,1,.55]},fade:`#141224`},pool:{id:3,light:{key:`#fffdf6`,rim:`#dff6ff`,fillTop:[1,1,1],fillBottom:[.8,.9,.93],room:[1,1,1],rim2:`#000000`,rim2Dir:[0,0,1],envLo:[.5,.7,.78],envHi:[1.35,1.55,1.75],envA:[0,0,0],envADir:[0,1,0],envB:[0,0,0],envBDir:[0,1,0],caustic:.16},floor:{shadow:`#8f8a86`,mark:`#a59c8e`,markAmt:.45,mirror:.26,mirrorFall:2.6,puddleLight:.8},water:{envLo:[.22,.36,.42],envHi:[1.35,1.55,1.75],rain:[.4,.56,.7,.4]},fade:`#e6f3f6`}},Ze=[`lilac`,`sakura`,`mint`,`cream`,`sky`,`dusk`],Qe={lilac:{top:`#f6f2f6`,bottom:`#e4dce8`,glow:`#3a3438`,floor:`#ece4ee`,shadow:`#b7a6c4`},sakura:{top:`#fbf1f3`,bottom:`#f3d6dd`,glow:`#3a3032`,floor:`#f6e2e7`,shadow:`#cf9fb0`},mint:{top:`#f1f8f5`,bottom:`#cfe7df`,glow:`#303a36`,floor:`#dcefe8`,shadow:`#8fb7ab`},cream:{top:`#fbf7ee`,bottom:`#f0e3c8`,glow:`#3a3628`,floor:`#f5ecd8`,shadow:`#c8ac80`},sky:{top:`#f0f6fc`,bottom:`#cbdff3`,glow:`#30363c`,floor:`#dbe8f6`,shadow:`#8fa9cc`},dusk:{top:`#4a4868`,bottom:`#2a2944`,glow:`#201c2c`,floor:`#35334f`,shadow:`#16152a`,dark:!0}};function $e(e){let t=String(e).replace(`#`,``),n=parseInt(t.length===3?t.replace(/./g,`$&$&`):t,16),r=[n>>16&255,n>>8&255,n&255],i=e=>`#`+e.map(e=>Math.round(e).toString(16).padStart(2,`0`)).join(``),a=(e,t)=>i(r.map(n=>n+(e-n)*t)),o=(r[0]*.2126+r[1]*.7152+r[2]*.0722)/255,s=e=>{let t=Math.min(o/e,1);return t*t*(3-2*t)},c=.1+.9*s(.55),l=o>.4?[52,50,58]:[28,26,36].map(e=>e*(.4+.6*s(.1)));return{top:a(255,.55*c),bottom:a(255,.12*c),glow:i(l),floor:a(255,.3*c),shadow:a(0,.42),dark:o<.3}}var et=e=>e<=.04045?e/12.92:((e+.055)/1.055)**2.4,tt=e=>{let t=parseInt(e.slice(1),16);return[t>>16&255,t>>8&255,t&255].map(e=>et(e/255))};function nt(e){let t=(e,t)=>{let[n,r]=[tt(e),tt(t)];return n.map((e,t)=>e/r[t])};return{lo:t(e.bottom,Qe.lilac.bottom),hi:t(e.top,Qe.lilac.top)}}function rt(e,t){let n=nt(t);return{envLo:e.envLo.map((e,t)=>e*n.lo[t]),envHi:e.envHi.map((e,t)=>e*n.hi[t])}}function it(e){let t=nt(e);return t.lo.map((e,n)=>(e+t.hi[n])/2)}var at=1/2.2,ot=.2;function st(e){return it(e).map(e=>ot+.8*Math.min(e**at,1))}function ct(e){Rn(1.5);let t=V.stage.setScene(e);H.scene=Xe[e]?e:`studio`,dt(),V.water.setRainStyle(t.id===1?`shower`:`rain`),V.sound.setScene&&V.sound.setScene(H.scene),ft(),t.rainOn&&!H.rain?(pt(!0),V.autoRain=!0):!t.rainOn&&V.autoRain&&(pt(!1),V.autoRain=!1),z.set({rainLabel:`scene.${H.scene}.rain`}),qe()}function lt(e,t){if(!Xe[e]||e===H.scene)return;if(t&&t.instant){V.sceneSwapId++,ct(e);return}let n=++V.sceneSwapId;document.body.classList.add(`scene-out`),Promise.all([V.stage.warmScene(e,V.camera),new Promise(e=>setTimeout(e,220))]).then(()=>{n===V.sceneSwapId&&(ct(e),setTimeout(()=>{if(n!==V.sceneSwapId)return;let e=document.body.classList;e.add(`scene-in`),e.remove(`scene-out`),setTimeout(()=>e.remove(`scene-in`),450)},60))})}function ut(e){H.backdrop=e,V.stage.setBackdrop(e),dt(),ft(),qe()}function dt(){let e=V.stage.sceneNow,t=e.water;V.water.setLook(e.id===0?{...t,...rt(t,V.stage.backdropNow)}:t)}function ft(){let e=V.stage.sceneNow,t=e.id===0;document.documentElement.style.setProperty(`--stage`,t?V.stage.backdropNow.bottom:e.fade),document.body.classList.toggle(`dim`,!!(t?V.stage.backdropNow.dark:e.dark))}function pt(e){H.rain=e,V.autoRain=!1,V.water.setRain(e),V.sound.setRain(e),z.set({rain:e})}function mt(e,t){V.rig.setPose(e,t)&&(V.water.shakeOff(),ht(),Ke(),t&&t.instant&&(V.wetmap.bake(),V.stage.bakeShadow(!0),V.stage.uniforms.floor.uLogoRect.value.y=Math.max(.27,V.rig.front+.05)))}function ht(){let e=V.rig.footprint;V.water.setFootprint(e.x,e.z,e.w,e.d),V.water.setLegCount(V.rig.solo?1:2);let t=V.rig.solo?2.45:2.5;Math.abs(q.dist-or.dist)<.02&&(q.dist+=t-or.dist),or.dist=t}var gt=.05,_t=.07,vt=.14;function yt(){let e=V.camera.position;if(V.rig.visibleLegs.every(t=>V.rig.distanceToLeg(t,e.x,e.y,e.z)>.21000000000000002))return-1;let t=V.surface.closest(e.x,e.y,e.z,vt);if(!t)return-1;let n=Math.hypot(e.x-t.x,e.y-t.y,e.z-t.z);return t.side<0||n<(V.rig.away[t.leg]?_t:gt)?t.leg:-1}function bt(){let e=-1;e=V.targetFlash.leg>=0&&performance.now()<V.targetFlash.until&&!V.rig.solo?1-V.targetFlash.leg:yt(),V.rig.setAway(0,+(e===0)),V.rig.setAway(1,+(e===1))}function xt(e=V.camera.position){return V.rig.awayNow[0]>0||V.rig.awayNow[1]>0?V.rig.awayNow[0]>V.rig.awayNow[1]?0:1:St(e)}function St(e){let t=V.rig.legs[0].axis[0],n=V.rig.legs[1].axis[0];return Math.hypot(e.x-t[0],e.y-t[1],e.z-t[2])<=Math.hypot(e.x-n[0],e.y-n[1],e.z-n[2])?0:1}var Ct={bulge:.0022,bulgeAt:.0065,bulgeSpread:.0085,dent:.0011,dentFrom:-.05,dentFull:-.008,dentEdge:[-.002,.003]},wt=(e,t,n)=>{let r=Math.min(Math.max((n-e)/(t-e),0),1);return r*r*(3-2*r)};function Tt(e){let{bulge:t,bulgeAt:n,bulgeSpread:r,dent:i,dentFrom:a,dentFull:o,dentEdge:s}=Ct;return t*Math.exp(-(((e-n)/r)**2))-i*wt(a,o,e)*(1-wt(s[0],s[1],e))}var Et=[[.132,.1],[.285,.5],[.425,.375],[.545,.1],[.7,1]];function Dt(e){let t=Et.findIndex(([t])=>t>=e);if(t<=0)return Et[t===0?0:Et.length-1][1];let[[n,r],[i,a]]=[Et[t-1],Et[t]],o=(e-n)/(i-n);return r*(1-o)+a*o}function Ot(e){let t=Fe(e),n=Se[t.length]||Se.thigh,r=!!n.bare,i=!r&&we[t.cuff]||we.plain,a=Ee[t.material]||Ee.sheer,o=!(t.pattern===`seam`&&!Oe(a))&&Ae[t.pattern]||Ae.none,s=be(t.color),c=!!n.tights,l=Me[t.secret]||Me.none,u=ge(s.dye).reduce((e,t,n)=>e+t*[.2126,.7152,.0722][n],0);return{spec:t,dye:s.dye,dye2:xe(t.color),sheen:s.sheen,shade:s.shade,through:s.through,sheenAmt:s.sheenAmt*a.sheen,stripe:s.stripe,outline:s.outline,denier:Math.max(t.denier,a.minDenier),pattern:o.id,gloss:a.gloss,cuffY:n.cuffY,hasCuff:+!c,cuffPress:c||r?0:Dt(n.cuffY),bare:+!!r,cuff:i.id,band:n.band,bow:!!i.bow&&!c,garter:t.garter&&t.length===`thigh`?1:0,toe:t.toe&&!r?1:0,mat:[a.wetClear,a.wetDark,a.shine,a.pearl],mat2:[a.knit,a.rib,a.sheenPow,a.knitScale],print:a.print,secret:r?0:l.id,secretColor:u>.55?`#e8456e`:`#ffd7e2`,wetDye:t.wetColor&&!r?be(t.wetColor).dye:null,fade0:.79,fade1:.868,water:r?B:a.water,skinFrom:r||c?1/0:n.cuffY}}function kt(e,t,n,r,i=!1){let a=e.pos.length/3;for(let i=0;i<=n;i++)for(let a=0;a<=t;a++)e.pos.push(...r(a/t,i/n));let o=t+1;for(let r=0;r<n;r++)for(let n=0;n<t;n++){let t=a+r*o+n,i=t+1,s=t+o,c=s+1;e.idx.push(t,i,c,t,c,s)}i&&e.seams.push([a,o,n])}function At(){let e={pos:[],idx:[],seams:[]},t=.021,n=.017;for(let r of[1,-1]){let i=e=>[r*t*Math.sin(Math.PI*e),n*.5*Math.sin(Math.PI*2*e)*(.75+Math.sin(Math.PI*e)*.25)],a=r*t*.56;kt(e,28,6,(e,r)=>{let o=i(e),s=1-r,c=a+(o[0]-a)*s,l=0+(o[1]-0)*s;return[c,l,8e-4+.0042*(.35+Math.min(1,Math.abs(c)/(t*.5))*.65)*Math.sqrt(1-s*s)*(1-Math.exp(-((l/(n*.12))**2))*.22)]})}for(let t of[1,-1])kt(e,4,6,(e,n)=>{let r=t*.34,i=n>.86?(n-.86)/.14*.0045*(1-Math.abs(e*2-1)):0,a=-(n*.026)+i,o=t*.0022+r*n*.026+(e-.5)*.0075*(.8+n*.3),s=Math.sin(n*5)*.0012;return[o,a,.0012+Math.sin(Math.PI*e)*.0016*(1-n*.4)+(s<0?s/3:s)]});kt(e,12,6,(e,t)=>{let n=e*Math.PI*2,r=t*Math.PI*.5;return[Math.cos(n)*.0042*Math.cos(r),Math.sin(n)*.0052*Math.cos(r),.0012+Math.sin(r)*.0046]},!0);let r=new k;r.setAttribute(`position`,new N(new Float32Array(e.pos),3)),r.setIndex(e.idx),r.computeVertexNormals();let i=r.attributes.normal.array;for(let[t,n,r]of e.seams)for(let e=0;e<=r;e++){let r=(t+e*n)*3,a=(t+e*n+n-1)*3;for(let e=0;e<3;e++){let t=(i[r+e]+i[a+e])/2;i[r+e]=i[a+e]=t}}return r}var jt=8e-4;function Mt(e,t,n=new Float64Array(16)){let r=e.pos,i=e.nrm,a=r.length/3,o=t-.016,s=1/0,c=-1/0,l=1/0,u=-1/0;for(let e=0;e<a;e++)Math.abs(r[e*3+1]-o)<.006&&(s=Math.min(s,r[e*3]),c=Math.max(c,r[e*3]),l=Math.min(l,r[e*3+2]),u=Math.max(u,r[e*3+2]));let d=(s+c)/2,f=(l+u)/2,p=-1,m=1/0;for(let e=0;e<a;e++){let t=Math.abs(r[e*3+1]-o);if(t>.006)continue;let n=Math.abs(Math.atan2(r[e*3]-d,r[e*3+2]-f)-.87)+t*20;n<m&&(m=n,p=e)}let h=[i[p*3],i[p*3+1],i[p*3+2]],g=[h[2],0,-h[0]],_=Math.hypot(g[0],g[2])||1;g=[g[0]/_,0,g[2]/_];let v=[h[1]*g[2]-h[2]*g[1],h[2]*g[0]-h[0]*g[2],h[0]*g[1]-h[1]*g[0]],y=v[1]>1e-6?(o-r[p*3+1])/v[1]:0,b=[r[p*3]+v[0]*y,o,r[p*3+2]+v[2]*y];return n.set([g[0],g[1],g[2],0,v[0],v[1],v[2],0,h[0],h[1],h[2],0,b[0]-h[0]*jt,b[1]-h[1]*jt,b[2]-h[2]*jt,1]),n}function Nt(e,t=U.target){V.rig.solo&&arguments.length<2&&(t=-1);for(let n=0;n<2;n++)(t!==0&&t!==1||n===t)&&(U.legs[n]=Fe({...U.legs[n],...e}),Ft(n))}function Pt(e,t){let n=Ot(t);return V.stage.setStocking(e,n,n.bow?Mt(V.legModel.collision,n.cuffY):null),n}function Ft(e){let t=Pt(e,U.legs[e]);V.rig.setBare(e,!!t.bare)&&V.water.reseat(e),V.wetmap.setLegWater(e,t.water,t.skinFrom),V.water.setLegWater(e,t.water,t.skinFrom,t.cuffPress)}function It(e){if(e===null){if(!V.previewBackup)return;U.legs[0]=V.previewBackup[0],U.legs[1]=V.previewBackup[1],V.previewBackup=null}else{V.previewBackup||=U.legs.slice();let t=Ie[e],n=t.legs||[t.both,t.both];for(let e=0;e<2;e++)U.legs[e]=Fe(n[e])}Ft(0),Ft(1)}function Lt(e){U.target=e,e!==0&&e!==1||V.rig.solo||(V.targetFlash={leg:e,until:performance.now()+900})}function Rt(e){V.previewBackup=null;let t=e.legs||[e.both,e.both];for(let e=0;e<2;e++)U.legs[e]=Fe({}),Nt(t[e],e);Ke()}function zt(){let e=Le();Rt(Math.random()<.8?{both:e}:{legs:[e,Le()]})}function Bt(){return{pose:V.rig.name,scene:H.scene,backdrop:H.backdrop,legs:U.legs,view:pr()}}function Vt(e){e.pose&&mt(e.pose,{instant:!0}),Rt({legs:e.legs}),e.backdrop&&ut(e.backdrop),e.scene&&lt(e.scene,{instant:!0}),e.view&&mr(e.view)}var Ht=new f;function Ut(e,t){let n=V.canvas.getBoundingClientRect();Ht.setFromCamera(new i((e-n.left)/n.width*2-1,-((t-n.top)/n.height)*2+1),V.camera);let r=Ht.ray.origin,a=Ht.ray.direction,o=V.surface.raycast(r.x,r.y,r.z,a.x,a.y,a.z,10,V.rig.awayLeg);return!o||o.ry>.83?null:{x:o.x,y:o.y,z:o.z,nx:o.nx,ny:o.ny,nz:o.nz}}function Wt(e){let t=V.camera.position,n=e.clone().sub(t).normalize(),r=V.surface.raycast(t.x,t.y,t.z,n.x,n.y,n.z,10,V.rig.awayLeg);return r?{x:r.x,y:r.y,z:r.z,nx:r.nx,ny:r.ny,nz:r.nz}:null}function Gt(e){navigator.userActivation?.hasBeenActive&&navigator.vibrate?.(e)}function Kt(e){return Math.min(.42,V.camera.position.distanceTo(new b(e.x,e.y,e.z))*.55)}function qt(e){V.water.throwAt(e,V.camera.position,{count:V.isMobile?26:32,reach:Kt(e)}),H.splashes++,Zt(),Gt(8)}function Jt(e){V.water.throwAt(e,V.camera.position,{count:V.isMobile?6:8,spread:.007,flight:.13,delay:.03,size:.85,reach:Kt(e)*.9})}function Yt(){V.sound.unlock();let e=V.rig.visibleLegs,t=e.length>1,n=!1;e.forEach((e,r)=>{let i=.32+Math.random()*.3,a=Wt(new b(...V.rig.point(e,0,i,.04)));if(!a)return;let o=Math.round((V.isMobile?120:170)*(t?.72:1));V.water.throwAt(a,V.camera.position,{count:o,spread:.045,size:1.25,flight:.24,reach:Math.min(.62,Kt(a)*1.4),lift:.16,delay:.1,wait:r*.07}),n=!0}),n&&(H.splashes++,Zt(),Gt([10,30,14]))}function Xt(){V.water.beads.length=0,V.water.drops.length=0,V.water.puddle.fill(0),V.wetmap.updateMat.uniforms.uDryRate.value=3.6,V.dryTimer=.8}function Zt(){H.splashes===1&&setTimeout(We,1600)}var Qt=(e,t)=>t!==void 0&&Object.hasOwn(e,t),$t=/^#[0-9a-f]{6}$/i,en=/^x[0-9a-f]{6}$/i,tn=e=>$t.test(e)?`x`+e.slice(1).toLowerCase():e,nn=(e,t)=>en.test(e)?`#`+e.slice(1).toLowerCase():Qt(t,e)?e:null,rn=e=>[e.length,e.cuff,+!!e.garter,e.material,e.denier,e.pattern,tn(e.color),e.secret,e.wetColor?tn(e.wetColor):`-`,...e.toe?[]:[0]].join(`.`);function an(e){let[t,n,r,i,a,o,s,c,l,u]=String(e||``).split(`.`),d={};return Qt(Se,t)&&(d.length=t),Qt(we,n)&&(d.cuff=n),d.garter=r===`1`,d.toe=u!==`0`,Qt(Ee,i)&&(d.material=i),ke.includes(Number(a))&&(d.denier=Number(a)),Qt(Ae,o)&&(d.pattern=o),nn(s||``,me)&&(d.color=nn(s,me)),Qt(Me,c)&&(d.secret=c),d.wetColor=l&&l!==`-`?nn(l,me):null,Fe(d)}var on=e=>String(Math.round(e*1e3)/1e3||0),sn=e=>[e.yaw-Math.PI*2*Math.floor((e.yaw+Math.PI)/(Math.PI*2)),e.pitch,e.dist,...e.target].map(on).join(`,`);function cn(e){let t=String(e||``).split(`,`).map(e=>e.trim()===``?NaN:Number(e));if(t.length!==6||!t.every(Number.isFinite))return;let[n,r,i,a,o,s]=t;return{yaw:n,pitch:r,dist:i,target:[a,o,s]}}function ln(e){let t=[`1`,e.pose,e.scene,tn(e.backdrop),rn(e.legs[0]),rn(e.legs[1])];return e.view&&t.push(sn(e.view)),`look=`+t.join(`~`)}function un(e){let t=/(?:^|[#&])look=([^&]*)/.exec(String(e||``));if(!t)return null;let n=t[1];try{n=decodeURIComponent(n)}catch{}let[r,i,a,o,s,c,l]=n.split(`~`);if(r!==`1`)return null;let u={legs:[an(s),an(c===void 0?s:c)]};Qt(Be,i)&&(u.pose=i),Qt(Xe,a)&&(u.scene=a),nn(o||``,Qe)&&(u.backdrop=nn(o,Qe));let d=cn(l);return d&&(u.view=d),u}var dn=(e,t)=>t.split(`#`)[0]+`#`+ln(e);function fn(){let e=dn(Bt(),location.href),t=()=>Ue(`hint.copied`,3400),n=()=>z.set({copyBox:{url:e,open:!0}});try{navigator.clipboard.writeText(e).then(t,n)}catch{n()}}function pn(){z.set(e=>({copyBox:e.copyBox&&{...e.copyBox,open:!1}}))}function mn(e){document.body.classList.toggle(`photo-open`,e),z.set(t=>({photo:{...t.photo,open:e}}))}function hn(){let e=V.canvas.width,t=V.canvas.height,n=document.createElement(`canvas`);n.width=e,n.height=t;let r=n.getContext(`2d`);r.drawImage(V.canvas,0,0);let i=Math.min(e,t)/720,a=Math.round(i*26),o=document.body.classList.contains(`dim`);r.textBaseline=`alphabetic`,r.fillStyle=o?`rgba(255, 255, 255, 0.92)`:`rgba(47, 40, 56, 0.86)`,r.font=Math.round(i*34)+`px "ZCOOL XiaoWei", "Songti SC", "STSong", "SimSun", serif`,r.fillText(`雨丝`,a,t-a-Math.round(i*20)),r.fillStyle=o?`rgba(255, 255, 255, 0.74)`:`rgba(92, 82, 108, 0.82)`,r.font=Math.round(i*13)+`px system-ui, -apple-system, "PingFang SC", "Microsoft YaHei", sans-serif`,r.fillText(`WET DENIER LAB`,a,t-a);let s=n.toDataURL(`image/jpeg`,.93),c=window.claude!==void 0,l=V.isMobile?`photo.tip.mobile`:c?`photo.tip.claude`:`photo.tip.desktop`;z.set(e=>({photo:{...e.photo,src:s,saveHidden:c,tip:l}})),mn(!0),Gt(12)}var gn=new Map;function _n(){V.canvas.addEventListener(`pointerdown`,e=>{V.sound.unlock();try{V.canvas.setPointerCapture(e.pointerId)}catch{}if(gn.set(e.pointerId,{x:e.clientX,y:e.clientY,x0:e.clientX,y0:e.clientY,t0:performance.now(),orbit:!1}),gn.size===2){V.pour=null;let[e,t]=[...gn.values()];V.pinch={d:Math.hypot(e.x-t.x,e.y-t.y),mx:(e.x+t.x)/2,my:(e.y+t.y)/2,dist:q.dist};return}let t=gn.get(e.pointerId);if(H.mode===`water`&&e.button===0){let n=Ut(e.clientX,e.clientY);n?V.pour={id:e.pointerId,x:e.clientX,y:e.clientY,acc:-.14,pending:n,age:0}:t.orbit=!0}else e.button===1?t.pan=!0:t.orbit=!0}),V.canvas.addEventListener(`mousedown`,e=>{e.button===1&&e.preventDefault()}),V.canvas.addEventListener(`pointermove`,e=>{let t=gn.get(e.pointerId);if(!t)return;let n=e.clientX-t.x,r=e.clientY-t.y;if(t.x=e.clientX,t.y=e.clientY,gn.size>=2&&V.pinch){let[e,t]=[...gn.values()],n=Math.hypot(e.x-t.x,e.y-t.y),r=(e.x+t.x)/2,i=(e.y+t.y)/2;q.dist=_.clamp(V.pinch.dist*V.pinch.d/Math.max(n,1),sr,cr),_r(r-V.pinch.mx,i-V.pinch.my),V.pinch.mx=r,V.pinch.my=i}else V.pour&&V.pour.id===e.pointerId?(V.pour.x=e.clientX,V.pour.y=e.clientY):t.pan?_r(n,r):t.orbit&&gr(n,r)});let e=e=>{let t=gn.get(e.pointerId);if(gn.delete(e.pointerId),V.pour&&V.pour.id===e.pointerId&&(V.pour.pending&&gn.size===0&&qt(V.pour.pending),V.pour=null),gn.size<2&&(V.pinch=null),t&&H.mode===`view`&&e.type===`pointerup`&&Math.hypot(t.x-t.x0,t.y-t.y0)<6&&performance.now()-t.t0<350){let e=Ut(t.x,t.y);e&&(q.target.set(e.x,e.y,e.z),q.dist=Math.min(q.dist,.65),vr())}};V.canvas.addEventListener(`pointerup`,e),V.canvas.addEventListener(`pointercancel`,e),V.canvas.addEventListener(`contextmenu`,e=>e.preventDefault()),V.canvas.addEventListener(`wheel`,e=>{e.preventDefault(),yr(Math.exp(e.deltaY*.0012),e.deltaY<0?Ut(e.clientX,e.clientY):null)},{passive:!1})}function vn(){_n();for(let e of[`pointerup`,`touchend`,`click`,`keydown`])addEventListener(e,()=>V.sound.unlock(),{capture:!0,passive:!0});Ge(`water`,!1),Ue(`hint.start`,0),addEventListener(`click`,e=>{let t=document.activeElement;e.detail>0&&t&&t.tagName===`BUTTON`&&t.blur()},!0),addEventListener(`keydown`,e=>{if(e.key===`Escape`){er(null),mn(!1),pn();return}let t=e.target.tagName;if(e.ctrlKey||e.metaKey||e.altKey||t===`INPUT`||t===`TEXTAREA`||t===`SELECT`||tr(`photo`))return;let n=e.key.length===1?e.key.toLowerCase():e.key,r=`1234567`.indexOf(n);(n!==` `||t!==`BUTTON`)&&(n===` `?(e.preventDefault(),Yt()):r>=0&&Ve[r]?mt(Ve[r]):n===`r`?(V.sound.unlock(),pt(!H.rain)):n===`s`?br():n===`d`?Xt():n===`p`?V.photoRequested=!0:n===`v`?Ge(H.mode===`water`?`view`:`water`):n===`c`?nr(`scene`):n===`w`?nr(`mat`):n===`ArrowLeft`||n===`ArrowRight`?(e.preventDefault(),gr(n===`ArrowLeft`?14:-14,0)):n===`ArrowUp`||n===`ArrowDown`?(e.preventDefault(),gr(0,n===`ArrowUp`?16:-16)):n===`+`||n===`=`?yr(1/1.2):n===`-`?yr(1.2):(n===`Home`||n===`0`)&&fr())}),V.uiBound=!0,qe(),Ke(),V.canvas.addEventListener(`pointerdown`,()=>{tr(`about`)&&er(null)})}var W={hip:[0,.9,.03],knee:[0,.49,.015],kneeY:[.415,.565],ankle:[.005,.075,.005],ankleY:[.06,.115],ankleBackY:[.05,.2],ankleBackZ:[-.03,.02],ankleHoldY:[.043,.01],ankleHoldEase:[.03,.096],toe:[0,.03,.135],toeZ:[.09,.18],toeY:[.085,.11]},yn=Math.PI/180,bn=e=>e.toFixed(4),xn=e=>`vec2(`+e.map(bn).join(`, `)+`)`,Sn=e=>`vec3(`+e.map(bn).join(`, `)+`)`,Cn=`
uniform mat3 uToeRot, uAnkleRot, uKneeRot;
uniform float uRigOn;
float smoothstepD(float edge0, float edge1, float x, out float deriv) {
  float t = clamp((x - edge0) / (edge1 - edge0), 0.0, 1.0);
  deriv = 6.0 * t * (1.0 - t) / (edge1 - edge0);
  return t * t * (3.0 - 2.0 * t);
}
void applyJoint(inout vec3 p, inout mat3 jac, mat3 rot, vec3 pivot, float weight, vec3 weightGrad) {
  vec3 off = rot * (p - pivot) - (p - pivot);
  jac = (mat3(1.0) + weight * (rot - mat3(1.0))) * jac + outerProduct(off, weightGrad);
  p += weight * off;
}
vec3 turnVec(vec3 v, vec3 axis, float c, float s) {
  return v * c + cross(axis, v) * s + axis * (dot(axis, v) * (1.0 - c));
}
// Turns p about pivot through the fraction "weight" of the rotation rot. Unlike applyJoint, which moves a point
// straight toward where the joint takes it, this carries it along the arc, so a bend keeps its thickness
// instead of dipping in halfway. "hold" lowers the point the move is worked out for: p moves as a point that
// far below it would.
void turnJoint(inout vec3 p, inout mat3 jac, mat3 rot, vec3 pivot, float weight, vec3 weightGrad, float hold, vec3 holdGrad) {
  vec3 axis = vec3(rot[1].z - rot[2].y, rot[2].x - rot[0].z, rot[0].y - rot[1].x);
  float sine = length(axis), angle = atan(sine, rot[0].x + rot[1].y + rot[2].z - 1.0);
  axis /= max(sine, 1e-9);
  float c = cos(angle * weight), s = sin(angle * weight);
  vec3 from = p - pivot - vec3(0.0, hold, 0.0), turned = turnVec(from, axis, c, s);
  jac = mat3(turnVec(jac[0], axis, c, s), turnVec(jac[1], axis, c, s), turnVec(jac[2], axis, c, s)) + outerProduct(cross(axis, turned) * angle, weightGrad) - outerProduct(turnVec(vec3(0.0, 1.0, 0.0), axis, c, s) - vec3(0.0, 1.0, 0.0), holdGrad);
  p += turned - from;
}
vec3 skinPosition(vec3 rest, out mat3 jac) {
  jac = mat3(1.0);
  if (uRigOn < 0.5) return rest;
  vec3 p = rest;
  float dToeZ, dToeY, dAnkle, dAnkleBack, dKnee;
  float toeZ = smoothstepD(${bn(W.toeZ[0])}, ${bn(W.toeZ[1])}, rest.z, dToeZ), sy = smoothstepD(${bn(W.toeY[0])}, ${bn(W.toeY[1])}, rest.y, dToeY);
  turnJoint(p, jac, uToeRot, ${Sn(W.toe)}, toeZ * (1.0 - sy), vec3(0.0, -toeZ * dToeY, dToeZ * (1.0 - sy)), 0.0, vec3(0.0));
  float ankleBack = 1.0 - smoothstepD(${bn(W.ankleBackZ[0])}, ${bn(W.ankleBackZ[1])}, rest.z, dAnkleBack);
  vec2 ankleY = mix(${xn(W.ankleY)}, ${xn(W.ankleBackY)}, ankleBack), ankleMove = ${xn(W.ankleBackY)} - ${xn(W.ankleY)};
  float ankleW = 1.0 - smoothstepD(ankleY.x, ankleY.y, rest.y, dAnkle);
  float ankleAt = clamp((rest.y - ankleY.x) / (ankleY.y - ankleY.x), 0.0, 1.0);
  vec2 ankleHold = mix(${xn([W.ankleHoldY[0],W.ankleHoldEase[0]])}, ${xn([W.ankleHoldY[1],W.ankleHoldEase[1]])}, ankleBack);
  float ankleEased = clamp(rest.y - ankleHold.x, 0.0, ankleHold.y) / ankleHold.y;
  float ankleAbove = 0.5 * ankleHold.y * ankleEased * ankleEased + max(rest.y - ankleHold.x - ankleHold.y, 0.0);
  float ankleHoldDz = dAnkleBack * (ankleEased * ${bn(W.ankleHoldY[1]-W.ankleHoldY[0])} + 0.5 * ankleEased * ankleEased * ${bn(W.ankleHoldEase[1]-W.ankleHoldEase[0])});
  turnJoint(p, jac, uAnkleRot, ${Sn(W.ankle)}, ankleW, vec3(0.0, -dAnkle, -dAnkle * dAnkleBack * mix(ankleMove.x, ankleMove.y, ankleAt)), ankleAbove, vec3(0.0, ankleEased, ankleHoldDz));
  float kneeW = 1.0 - smoothstepD(${bn(W.kneeY[0])}, ${bn(W.kneeY[1])}, rest.y, dKnee);
  applyJoint(p, jac, uKneeRot, ${Sn(W.knee)}, kneeW, vec3(0.0, -dKnee, 0.0));
  return p;
}
vec3 skinNormal(mat3 jac, vec3 n) {
  return normalize(mat3(cross(jac[1], jac[2]), cross(jac[2], jac[0]), cross(jac[0], jac[1])) * n);
}
`,wn=.44,Tn=.006,En=1/70;function Dn(e,t){let n=Math.min(Math.max((e-(t-Tn))/(2*Tn),0),1);return n*n*(3-2*n)}var On=`
${Cn}uniform vec2 uBakeSlot;
varying vec3 vBakePos, vBakeNormal;
varying float vBakeRestY;
void main() {
  mat3 jac;
  vec3 p = skinPosition(position, jac);
  vBakeRestY = position.y;
  vBakePos = (modelMatrix * vec4(p, 1.0)).xyz;
  vBakeNormal = mat3(modelMatrix) * skinNormal(jac, normal);
  gl_Position = vec4((uv.x * uBakeSlot.x + uBakeSlot.y) * 2.0 - 1.0, uv.y * 2.0 - 1.0, 0.0, 1.0);
}
`,kn=`
uniform float uBakeMode, uBakeSize;
varying vec3 vBakePos, vBakeNormal;
varying float vBakeRestY;
void main() {
  if (uBakeMode < 0.5) {
    // Alpha is 0 where the map has no surface, and elsewhere 1 plus the surface's height on the leg at rest,
    // which tells the fabric from the bare skin above it (WET_SURFACE_GLSL).
    gl_FragColor = vec4(vBakePos - vec3(0.0, ${wn.toFixed(2)}, 0.0), 1.0 + max(vBakeRestY, 0.0));
    return;
  }
  vec3 dpx = dFdx(vBakePos) * uBakeSize, dpy = dFdy(vBakePos) * uBakeSize;
  vec3 n = normalize(cross(dpx, dpy));
  vec3 downhill = vec3(n.x * n.y, n.y * n.y - 1.0, n.z * n.y);
  float e11 = dot(dpx, dpx), e12 = dot(dpx, dpy), e22 = dot(dpy, dpy), det = e11 * e22 - e12 * e12;
  float b1 = dot(dpx, downhill), b2 = dot(dpy, downhill);
  vec2 flow = det > 1e-12 ? vec2(e22 * b1 - e12 * b2, -e12 * b1 + e11 * b2) / det : vec2(0.0);
  float ny = normalize(vBakeNormal).y;
  gl_FragColor = vec4(clamp(flow, -4.0, 4.0), sqrt(max(0.0, 1.0 - ny * ny)), 1.0);
}
`,An=`
uniform vec2 uLegTop;
float hasSurface(float posAlpha) {
  return step(0.5, posAlpha);
}
float skinAbove(vec2 uv, float posAlpha) {
  float top = uv.x < 0.5 ? uLegTop.x : uLegTop.y;
  return smoothstep(top - ${Tn.toFixed(3)}, top + ${Tn.toFixed(3)}, posAlpha - 1.0);
}
`,jn=`
varying vec2 vUv;
void main() {
  vUv = uv;
  gl_Position = vec4(position.xy, 0.0, 1.0);
}
`,Mn=`
uniform sampler2D uWetPrev, uPosMap, uFlowMap;
uniform vec2 uTexel, uAtlasScale;
uniform float uDt, uDryRate, uAbsorbRate, uFlowSpeed, uWickRate;
uniform vec4 uLegWater[2], uSkinWater;
varying vec2 vUv;
${An}void main() {
  vec4 state = texture2D(uWetPrev, vUv);
  float valid = texture2D(uPosMap, vUv).a;
  vec2 offs[4];
  offs[0] = vec2(uTexel.x, 0.0);
  offs[1] = -offs[0];
  offs[2] = vec2(0.0, uTexel.y);
  offs[3] = -offs[2];
  if (valid < 0.5) {
    vec4 sum = vec4(0.0);
    float wsum = 0.0;
    for (int i = 0; i < 4; i++) {
      float w = hasSurface(texture2D(uPosMap, vUv + offs[i]).a);
      sum += texture2D(uWetPrev, vUv + offs[i]) * w;
      wsum += w;
    }
    gl_FragColor = wsum > 0.0 ? sum / wsum : vec4(0.0);
    return;
  }
  float soak = state.r, film = state.g, fresh = state.b;
  // How the surface takes water: as the leg's fabric does, or, above the stocking, as bare skin does.
  vec4 water = mix(vUv.x < 0.5 ? uLegWater[0] : uLegWater[1], uSkinWater, skinAbove(vUv, valid));
  vec3 flow = texture2D(uFlowMap, vUv).rgb;
  float slide = smoothstep(0.35, 1.1, film) * flow.z;
  vec2 upUv = vUv - flow.xy * uAtlasScale * uFlowSpeed * slide * uDt;
  float upFilm = texture2D(uWetPrev, upUv).g * hasSurface(texture2D(uPosMap, upUv).a);
  film = mix(film, max(upFilm, film * 0.6), slide * 0.9);
  float absorb = min(film, uAbsorbRate * water.x * uDt);
  film -= absorb;
  soak += absorb * 0.9;
  float wick = 0.0;
  for (int i = 0; i < 4; i++) {
    float w = hasSurface(texture2D(uPosMap, vUv + offs[i]).a);
    wick += (texture2D(uWetPrev, vUv + offs[i]).r - state.r) * w;
  }
  soak += wick * uWickRate * water.y * uDt;
  soak = max(0.0, soak - uDryRate * uDt);
  film = max(0.0, film - (uDryRate * 1.5 + water.z) * uDt);
  // The flash of fresh water fades by itself, and adds up without limit where water keeps hitting. Wiping dry (a
  // dry rate above the air's own) takes it along with the rest, however much has piled up.
  fresh = max(0.0, fresh - uDt * 2.2) * exp(-max(uDryRate - ${En}, 0.0) * 3.0 * uDt);
  gl_FragColor = vec4(min(soak, 1.6), min(film, 1.6), fresh, 1.0);
}
`,Nn=`
attribute vec4 aRect, aA, aB, aAmt;
varying vec2 vUv;
varying vec4 vStampA, vStampB, vStampAmt;
void main() {
  vec2 uv = mix(aRect.xy, aRect.zw, position.xy * 0.5 + 0.5);
  vUv = uv;
  vStampA = aA;
  vStampB = aB;
  vStampAmt = aAmt;
  gl_Position = vec4(uv * 2.0 - 1.0, 0.0, 1.0);
}
`,Pn=`
uniform sampler2D uPosMap;
uniform vec2 uLegTake;
uniform float uSkinTake;
varying vec2 vUv;
varying vec4 vStampA, vStampB, vStampAmt;
${An}float hash31(vec3 p) {
  p = fract(p * 0.3183099 + 0.1);
  p *= 17.0;
  return fract(p.x * p.y * p.z * (p.x + p.y + p.z));
}
float valueNoise3(vec3 x) {
  vec3 i = floor(x), f = fract(x);
  f = f * f * (3.0 - 2.0 * f);
  return mix(mix(mix(hash31(i), hash31(i + vec3(1, 0, 0)), f.x), mix(hash31(i + vec3(0, 1, 0)), hash31(i + vec3(1, 1, 0)), f.x), f.y), mix(mix(hash31(i + vec3(0, 0, 1)), hash31(i + vec3(1, 0, 1)), f.x), mix(hash31(i + vec3(0, 1, 1)), hash31(i + vec3(1, 1, 1)), f.x), f.y), f.z);
}
void main() {
  vec4 posTex = texture2D(uPosMap, vUv);
  if (posTex.a < 0.5) discard;
  vec3 p = posTex.xyz + vec3(0.0, ${wn.toFixed(2)}, 0.0);
  vec3 a = vStampA.xyz, b = vStampB.xyz;
  float radius = vStampA.w;
  vec3 ap = p - a, ab = b - a;
  float t = clamp(dot(ap, ab) / max(dot(ab, ab), 1e-12), 0.0, 1.0);
  float d = length(ap - ab * t);
  if (d > radius * 1.35) discard;
  float seed = vStampAmt.w;
  float rough = vStampB.w;
  float nz = valueNoise3(p * 190.0 + seed * 7.1) * 0.62 + valueNoise3(p * 470.0 + seed * 3.3) * 0.38;
  float r = radius * mix(1.0, 0.70 + 0.62 * nz, rough);
  float mask = 1.0 - smoothstep(r * 0.80, r, d);
  float core = 1.0 - smoothstep(0.0, r, d);
  float amt = mask * (0.6 + 0.4 * core);
  // How much of the water soaks in: the take of the leg's fabric, or, above the stocking, of bare skin.
  float take = mix(vUv.x < 0.5 ? uLegTake.x : uLegTake.y, uSkinTake, skinAbove(vUv, posTex.a));
  gl_FragColor = vec4(vStampAmt.x * take * amt, vStampAmt.yz * amt, 0.0);
}
`;function Fn(){let e=V.canvas.clientWidth,t=V.canvas.clientHeight,n=(V.isMobile?22e5:42e5)*V.resolutionScale,r=Math.min(window.devicePixelRatio||1,V.isMobile?2.5:2,Math.sqrt(n/(e*t)));V.renderer.setPixelRatio(r),V.renderer.setSize(e,t,!1),V.camera.aspect=e/t,V.camera.fov=e/t<.75?34:30,V.camera.updateProjectionMatrix();let a=V.renderer.getDrawingBufferSize(new i);V.sceneTarget.setSize(a.x,a.y),V.stage&&(V.stage.viewport.copy(a),V.stage.resizeMirror(a.x,a.y,V.isMobile?.34:.5))}var In=new b;function Ln(e,t,n){return In.set(e,t,n).project(V.camera),Number.isFinite(In.x)?_.clamp(In.x*.75,-.75,.75):0}var G={t:0,frames:0,steps:0,hold:3};function Rn(e){G.hold=Math.max(G.hold,e),G.t=0,G.frames=0}function zn(e){if(G.steps>=3||document.hidden)return;if(G.hold>0||V.rig.moving){G.hold-=e,G.t=0,G.frames=0;return}if(G.t+=e,G.frames++,G.t<2.5)return;let t=G.frames/G.t;G.t=0,G.frames=0,t>=42||(G.steps++,G.steps===2?V.stage.setMirror(!1):(V.resolutionScale*=.66,Fn()))}function Bn(){let e=q.cur;return gn.size===0&&!V.pour&&!V.rig.moving&&!H.rain&&V.shakeTime<=0&&V.water.drops.length===0&&!V.water.sliding&&Math.abs(q.yaw-e.yaw)<.001&&Math.abs(q.pitch-e.pitch)<.001&&Math.abs(q.dist-e.dist)<.001&&e.target.distanceToSquared(q.target)<1e-7&&Math.abs(V.sheetZoomGoal-V.sheetZoom)<.003&&V.insetShift===V.insetShiftGoal&&qn.length===0}function Vn(){V.wetmap&&(V.wetmap.restore(),V.stage.restore(),Yn(),Rn(1.5))}function Hn(e){requestAnimationFrame(Hn),V.renderer.getContext().isContextLost()||(!V.isMobile||(V.idle=Bn(),!(e-V.lastFrameTime<(V.idle?30:10.5))))&&(V.lastFrameTime=e,Un(e))}function Un(e,t){let n=t===void 0?Math.min(.05,(e-V.lastTime)/1e3):t;V.lastTime=e;let r=n*(H.slow?.2:1);hr(n),V.stage.aimLights(q.cur.yaw,q.cur.pitch),V.stage.uniforms.floor.uFloorFade.value=_.smoothstep(.04-V.camera.position.y,0,.04),bt();let i=V.rig.update(n);(i===`moving`||i===`settled`)&&V.wetmap.bake(i===`settled`),V.oddFrame=!V.oddFrame,qn.length&&!i&&!V.rig.moving&&(!V.isMobile||V.oddFrame)?$n(qn.shift()):V.frameCount++%40==0&&Qn(),(i||!V.isMobile||V.oddFrame)&&V.stage.bakeShadow(!!i),V.stage.setOrder(xt());let a=V.stage.uniforms.floor.uLogoRect.value;if(a.y+=(Math.max(.27,V.rig.front+.05)-a.y)*(1-Math.exp(-n*6)),V.pour){if(V.pour.pending)V.pour.age+=n,V.pour.age>.06&&(qt(V.pour.pending),V.pour.pending=null);else if(V.pour.acc+=n,V.pour.acc>.045){V.pour.acc=0;let e=Ut(V.pour.x,V.pour.y);e&&Jt(e)}}if(V.reducedMotionQuery.matches&&(V.shakeTime=0),V.shakeTime>0){V.shakeTime=Math.max(0,V.shakeTime-n);let e=V.shakeTime*.006;V.camera.position.x+=(Math.random()-.5)*e,V.camera.position.y+=(Math.random()-.5)*e,V.camera.updateMatrixWorld()}V.idle||zn(n),V.dryTimer>0&&(V.dryTimer-=n,V.dryTimer<=0&&(V.wetmap.updateMat.uniforms.uDryRate.value=En)),V.water.update(r),V.wetmapDt+=r,(!V.isMobile||V.oddFrame)&&(V.wetmap.update(V.wetmapDt),V.wetmapDt=0),V.stage.uniforms.fabric.uWetMap.value=V.wetmap.texture,V.stage.uniforms.floor.uTime.value=V.water.time,V.stage.uniforms.fabric.uTime.value=V.water.time;let o=V.stage.uniforms.bg;o.uBackdropTime.value=V.water.time,o.uPixelAngle.value=Math.tan(_.degToRad(V.camera.fov/2))*2/V.stage.viewport.y,o.uFocusDist.value=V.camera.position.distanceTo(q.cur.target),o.uRain.value+=(+!!H.rain-o.uRain.value)*(1-Math.exp(-n*3));let s=V.water.events;if(s.impacts){let e=1/Math.max(s.energy,1e-9);V.sound.splash(Math.min(1,s.energy*.7),Ln(s.ex*e,s.ey*e,s.ez*e))}if(s.energy>2.5&&!H.slow&&(V.shakeTime=Math.max(V.shakeTime,.22)),s.floor&&V.sound.drip(Math.random(),Ln(s.fx,0,s.fz)),s.impacts=0,s.energy=0,s.floor=0,s.ex=s.ey=s.ez=0,V.stage.renderMirror(V.camera),V.renderer.setRenderTarget(V.sceneTarget),V.renderer.clear(),V.renderer.render(V.stage.scene,V.camera),V.renderer.setRenderTarget(null),V.renderer.clear(),V.stage.blit(V.sceneTarget.texture,V.sceneTarget.depthTexture),V.water.sync(V.camera,V.sceneTarget.texture,V.stage.viewport,V.stage.uniforms.light.uKeyDir.value),V.renderer.render(V.water.scene,V.camera),V.photoRequested&&(V.photoRequested=!1,hn()),V.captureRequest){let{name:e,done:t}=V.captureRequest;V.captureRequest=null,fetch(`/__capture?name=`+e,{method:`POST`,body:V.canvas.toDataURL(`image/png`)}).then(t,t)}}function Wn(e,t){let n=new y(e,t,{type:ee,samples:4,stencilBuffer:!0});return n.depthTexture=new T(e,t,se),n.depthTexture.format=I,n.resolveStencilBuffer=!1,n}var Gn={w:180,h:240},Kn={presets:[],scenes:{}},qn=[],Jn={presets:``,scenes:``};function Yn(){Jn.presets=Jn.scenes=``,qn.length=0}var Xn=()=>V.previewBackup??U.legs;function Zn(e){if(!V.uiBound)return;let t=e===`presets`?V.rig.name:[V.rig.name,H.backdrop,JSON.stringify(Xn())].join(`|`);if(Jn[e]!==t){Jn[e]=t;for(let t=qn.length-1;t>=0;t--)qn[t].kind===e&&qn.splice(t,1);if(e===`presets`)Ie.forEach((t,n)=>qn.push({kind:e,canvas:Kn.presets[n],legs:t.legs||[t.both,t.both]}));else for(let n of Ye)V.stage.warmScene(n,V.camera).then(()=>{Jn.scenes===t&&qn.push({kind:e,canvas:Kn.scenes[n],scene:n})})}}function Qn(){tr(`scene`)&&Zn(`scenes`),tr(`mat`)&&V.uiBound&&z.get().wardrobe.tab===`preset`&&Zn(`presets`)}function $n(e){Rn(.8);let t=Gn.w,n=Gn.h;V.thumbTarget||(V.thumbTarget=Wn(t,n),V.thumbReadTarget=new y(t,n),V.thumbPixels=new Uint8Array(t*n*4));let r=V.stage.uniforms.bg,i=V.stage.uniforms.floor,a=V.stage.uniforms.fabric,o={scene:H.scene,vx:V.stage.viewport.x,vy:V.stage.viewport.y,line:V.stage.lineWidth.value,pix:r.uPixelAngle.value,focus:r.uFocusDist.value,fade:r.uFloorFade.value,puddle:i.uPuddleTex.value,wet:a.uWetMap.value};e.scene&&e.scene!==o.scene&&V.stage.setScene(e.scene);let s=e.legs?e.legs.map(e=>Fe(e)):V.previewBackup;if(s)for(let e=0;e<2;e++)Pt(e,s[e]);let c=.62,l=.1,u=V.rig.solo?2.02:2.18,d=or.target,f=Math.cos(l);V.thumbCamera.position.set(d.x+Math.sin(c)*f*u,d.y+Math.sin(l)*u,d.z+Math.cos(c)*f*u),V.thumbCamera.lookAt(d),V.thumbCamera.updateMatrixWorld(),V.stage.viewport.set(t,n),V.stage.lineWidth.value=.75,r.uPixelAngle.value=Math.tan(_.degToRad(15))*2/n,r.uFocusDist.value=u,r.uFloorFade.value=0;let p=i.uMirrorStrength.value;i.uMirrorStrength.value=0,i.uPuddleTex.value=V.stage.blank,a.uWetMap.value=V.stage.blank;let m=V.rig.awayNow[0]>0||V.rig.awayNow[1]>0;if(m&&V.rig.applyOpacity(!0),V.stage.aimLights(c,l),V.stage.bakeShadow(m),V.stage.setOrder(St(V.thumbCamera.position)),V.renderer.setRenderTarget(V.thumbTarget),V.renderer.clear(),V.renderer.render(V.stage.scene,V.thumbCamera),V.renderer.setRenderTarget(V.thumbReadTarget),V.renderer.clear(),V.stage.blit(V.thumbTarget.texture,V.thumbTarget.depthTexture),V.renderer.readRenderTargetPixels(V.thumbReadTarget,0,0,t,n,V.thumbPixels),V.renderer.setRenderTarget(null),e.scene&&e.scene!==o.scene?V.stage.setScene(o.scene):i.uMirrorStrength.value=p,s)for(let e=0;e<2;e++)Pt(e,U.legs[e]);V.stage.viewport.set(o.vx,o.vy),V.stage.lineWidth.value=o.line,r.uPixelAngle.value=o.pix,r.uFocusDist.value=o.focus,r.uFloorFade.value=o.fade,i.uPuddleTex.value=o.puddle,a.uWetMap.value=o.wet,m&&V.rig.applyOpacity(),V.stage.aimLights(q.cur.yaw,q.cur.pitch),V.stage.bakeShadow(m);let h=e.canvas.getContext(`2d`),g=h.createImageData(t,n),v=t*4;for(let e=0;e<n;e++)g.data.set(V.thumbPixels.subarray((n-1-e)*v,(n-e)*v),e*v);h.putImageData(g,0,0)}var K={wide:!1,roomy:!1,insetL:0,insetR:0};function er(e){let t=document.body.classList;if(K.roomy)(e===`mat`||e===`scene`)&&t.toggle(e+`-open`),t.toggle(`about-open`,e===`about`);else for(let n of[`mat`,`scene`,`about`])t.toggle(n+`-open`,n===e);rr()}var tr=e=>document.body.classList.contains(e+`-open`),nr=e=>er(K.roomy||!tr(e)?e:null);function rr(){let e=document.body.classList;e.toggle(`sheet-open`,e.contains(`mat-open`)||e.contains(`scene-open`)),z.set({panels:{mat:e.contains(`mat-open`),scene:e.contains(`scene-open`),about:e.contains(`about-open`)}}),ar(),Qn()}function ir(){let e=document.body.classList,t=K.roomy;K.wide=V.wideQuery.matches,K.roomy=K.wide&&V.roomyQuery.matches,e.toggle(`wide`,K.wide),e.toggle(`short`,K.wide&&innerHeight<560),e.toggle(`roomy`,K.roomy),e.toggle(`fine`,V.finePointerQuery.matches),K.roomy&&!t?(e.add(`mat-open`,`scene-open`),e.remove(`about-open`),rr()):!K.roomy&&t?er(null):ar()}function ar(){let e=document.body.classList,t=0,n=0;if(K.wide){let r=Re(`.dock`),i=e.contains(`mat-open`)?Re(`#materials`):e.contains(`scene-open`)?Re(`#scenes`):null;t=r.offsetLeft+r.offsetWidth+10,i&&(n=innerWidth-(K.roomy?Re(`.side`):i).offsetLeft+10)}K.insetL=t,K.insetR=n;let r=document.documentElement.style;r.setProperty(`--inset-l`,t+`px`),r.setProperty(`--stage-x`,K.wide?t+(innerWidth-n-t)/2+`px`:`50%`)}var or={yaw:.62,pitch:.1,dist:2.45,target:new b(0,.43,.035)},q={yaw:or.yaw,pitch:or.pitch,dist:or.dist,target:or.target.clone(),cur:{yaw:or.yaw+.5,pitch:.18,dist:or.dist+.4,target:or.target.clone()}},sr=.2,cr=3.2,lr=-1.3,ur=1.15;function dr(e){let t=Math.PI*2;return e+t*Math.round((q.cur.yaw-e)/t)}function fr(){q.yaw=dr(or.yaw),q.pitch=or.pitch,q.dist=or.dist,q.target.copy(or.target)}function pr(){return{yaw:q.yaw,pitch:q.pitch,dist:q.dist,target:[q.target.x,q.target.y,q.target.z]}}function mr(e){q.yaw=dr(e.yaw),q.pitch=_.clamp(e.pitch,lr,ur),q.dist=_.clamp(e.dist,sr,cr),q.target.set(...e.target),vr()}function hr(e){let t=1-Math.exp(-e*9),n=q.cur;n.yaw+=(q.yaw-n.yaw)*t,n.pitch+=(q.pitch-n.pitch)*t,n.dist+=(q.dist-n.dist)*t,n.target.lerp(q.target,t);let r=Math.cos(n.pitch);V.camera.position.set(n.target.x+Math.sin(n.yaw)*r*n.dist,n.target.y+Math.sin(n.pitch)*n.dist,n.target.z+Math.cos(n.yaw)*r*n.dist),V.camera.lookAt(n.target),V.camera.updateMatrixWorld();let i=V.canvas.clientWidth,a=V.canvas.clientHeight,o=1-Math.exp(-e*10);if(V.sheetZoomGoal=!K.wide&&document.body.classList.contains(`sheet-open`)?1:0,V.sheetZoom+=(V.sheetZoomGoal-V.sheetZoom)*o,V.insetShiftGoal=K.wide?(K.insetR-K.insetL)/2:0,V.insetShift+=(V.insetShiftGoal-V.insetShift)*o,Math.abs(V.insetShiftGoal-V.insetShift)<.4&&(V.insetShift=V.insetShiftGoal),V.sheetZoom>.002){let e=1+V.sheetZoom*.75,t=i/e,n=a/e;V.camera.setViewOffset(t,n,-(i-t)/2,-a*.03*V.sheetZoom,i,a)}else Math.abs(V.insetShift)>.4?V.camera.setViewOffset(i,a,V.insetShift,0,i,a):V.camera.view&&V.camera.view.enabled&&V.camera.clearViewOffset()}function gr(e,t){q.yaw-=e*.0085,q.pitch=_.clamp(q.pitch+t*.005,lr,ur)}function _r(e,t){let n=q.dist*2*Math.tan(_.degToRad(V.camera.fov/2))/V.canvas.clientHeight,r=new b().setFromMatrixColumn(V.camera.matrixWorld,0),i=new b().setFromMatrixColumn(V.camera.matrixWorld,1);q.target.addScaledVector(r,-e*n).addScaledVector(i,t*n),vr()}function vr(){let e=q.target;e.x=_.clamp(e.x,-.25,.25),e.y=_.clamp(e.y,.02,.86),e.z=_.clamp(e.z,-.2,.35)}function yr(e,t){q.dist=_.clamp(q.dist*e,sr,cr),t&&e<1&&(q.target.lerp(new b(t.x,t.y,t.z),.18),vr())}var J=e=>(...t)=>{V.uiBound&&e(...t)};function br(){H.slow=!H.slow,z.set({slow:H.slow}),H.slow&&Ue(`hint.slow`,2600)}function xr(e,t){Nt(e===`denier`?{denier:Number(t)}:e===`garter`?t===`1`?{garter:!0,length:`thigh`}:{garter:!1}:e===`toe`?{toe:t===`1`}:e===`wetColor`?{wetColor:t||null}:{[e]:t})}var Y={setMode:J(e=>{H.mode!==e&&Ge(e)}),toggleAbout:J(()=>er(tr(`about`)?null:`about`)),closeAbout:J(()=>er(null)),toggleWardrobe:J(()=>nr(`mat`)),toggleScenes:J(()=>nr(`scene`)),bucket:J(()=>Yt()),dry:J(()=>Xt()),toggleRain:J(()=>{V.sound.unlock(),pt(!H.rain)}),toggleSlow:J(br),relayout:J(ir),toggleSound:J(()=>{V.sound.unlock();let e=!z.get().soundOn;z.set({soundOn:e}),V.sound.setEnabled(e)}),zoomIn:J(()=>yr(1/1.25)),zoomOut:J(()=>yr(1.25)),resetView:J(()=>fr()),requestPhoto:J(()=>{V.photoRequested=!0}),closePhoto:J(()=>mn(!1)),share:J(()=>fn()),closeCopyBox:pn,showTab:J(e=>Je(e)),pose:J(e=>{mt(e),Ke()}),preset:J(e=>{Rt(Ie[e]),Ke()}),previewPreset:J(e=>It(e)),target:J(e=>{Lt(e),Ke()}),wearChip:J((e,t)=>{xr(e,t),Ke()}),wearColor:J(e=>{Nt({color:e}),Ke()}),random:J(()=>{zt(),Ke()}),scene:J(e=>{lt(e),qe()}),backdrop:J(e=>{ut(e),qe()})};function X(e,t){return(0,L.useSyncExternalStore)(e.subscribe,()=>t(e.get()))}var Z=n();function Sr(){return(0,Z.jsxs)(`svg`,{viewBox:`0 0 24 24`,children:[(0,Z.jsx)(`path`,{d:`M4.5 8.2h3l1.4-2.2h6.2l1.4 2.2h3a1 1 0 0 1 1 1v8.6a1 1 0 0 1-1 1h-15a1 1 0 0 1-1-1V9.2a1 1 0 0 1 1-1z`,fill:`none`,stroke:`currentColor`,strokeWidth:`1.7`,strokeLinejoin:`round`}),(0,Z.jsx)(`circle`,{cx:`12`,cy:`13.2`,r:`3.3`,fill:`none`,stroke:`currentColor`,strokeWidth:`1.7`})]})}function Cr(){return(0,Z.jsxs)(`svg`,{viewBox:`0 0 24 24`,children:[(0,Z.jsx)(`circle`,{cx:`12`,cy:`12`,r:`8.2`,fill:`none`,stroke:`currentColor`,strokeWidth:`1.7`}),(0,Z.jsx)(`path`,{d:`M12 11v5.2`,stroke:`currentColor`,strokeWidth:`1.9`,strokeLinecap:`round`}),(0,Z.jsx)(`circle`,{cx:`12`,cy:`7.9`,r:`1.15`,fill:`currentColor`})]})}function wr(){return(0,Z.jsxs)(`svg`,{viewBox:`0 0 24 24`,children:[(0,Z.jsx)(`circle`,{cx:`12`,cy:`12`,r:`8.2`,fill:`none`,stroke:`currentColor`,strokeWidth:`1.7`}),(0,Z.jsx)(`path`,{d:`M3.8 12h16.4M12 3.8c2.2 2.3 3.3 5 3.3 8.2s-1.1 5.9-3.3 8.2c-2.2-2.3-3.3-5-3.3-8.2s1.1-5.9 3.3-8.2z`,fill:`none`,stroke:`currentColor`,strokeWidth:`1.5`,strokeLinejoin:`round`})]})}function Tr(){return(0,Z.jsxs)(`svg`,{viewBox:`0 0 24 24`,children:[(0,Z.jsx)(`path`,{d:`M4 9.5h3.2L12 5.5v13l-4.8-4H4z`,fill:`currentColor`}),(0,Z.jsx)(`path`,{className:`wave`,d:`M15.5 9a4.2 4.2 0 0 1 0 6M18 6.6a7.6 7.6 0 0 1 0 10.8`,fill:`none`,stroke:`currentColor`,strokeWidth:`1.7`,strokeLinecap:`round`}),(0,Z.jsx)(`path`,{className:`mute`,d:`M15.5 9.5l5 5m0-5l-5 5`,stroke:`currentColor`,strokeWidth:`1.7`,strokeLinecap:`round`})]})}function Er(){return(0,Z.jsx)(`svg`,{viewBox:`0 0 24 24`,children:(0,Z.jsx)(`path`,{d:`M7 7l10 10M17 7L7 17`,stroke:`currentColor`,strokeWidth:`1.8`,strokeLinecap:`round`})})}function Dr(){return(0,Z.jsxs)(`svg`,{viewBox:`0 0 24 24`,children:[(0,Z.jsx)(`path`,{d:`M12 3.5c3 4.1 5 6.9 5 9.6a5 5 0 0 1-10 0c0-2.7 2-5.5 5-9.6z`,fill:`currentColor`}),(0,Z.jsx)(`path`,{className:`stroke-on-ink opacity-90`,d:`M10 14.2a2.2 2.2 0 0 0 2 2`,fill:`none`,strokeWidth:`1.4`,strokeLinecap:`round`})]})}function Or(){return(0,Z.jsxs)(`svg`,{viewBox:`0 0 24 24`,children:[(0,Z.jsx)(`path`,{d:`M12 4.5a7.5 7.5 0 1 1-7.1 5.1`,fill:`none`,stroke:`currentColor`,strokeWidth:`1.8`,strokeLinecap:`round`}),(0,Z.jsx)(`path`,{d:`M3.6 5.6l1.4 4.3 4.2-1.6`,fill:`none`,stroke:`currentColor`,strokeWidth:`1.8`,strokeLinecap:`round`,strokeLinejoin:`round`}),(0,Z.jsx)(`circle`,{cx:`12`,cy:`12`,r:`2.2`,fill:`currentColor`})]})}function kr(){return(0,Z.jsxs)(`svg`,{viewBox:`0 0 24 24`,children:[(0,Z.jsx)(`path`,{d:`M4 18.5c2.6 1.4 13.4 1.4 16 0`,fill:`none`,stroke:`currentColor`,strokeWidth:`1.8`,strokeLinecap:`round`}),(0,Z.jsx)(`path`,{d:`M7.6 16.2c-.9-2.4-.2-4.6 1.5-6M16.4 16.2c.9-2.4.2-4.6-1.5-6M12 15.6V11`,fill:`none`,stroke:`currentColor`,strokeWidth:`1.8`,strokeLinecap:`round`}),(0,Z.jsx)(`circle`,{cx:`12`,cy:`7`,r:`1.7`,fill:`currentColor`}),(0,Z.jsx)(`circle`,{cx:`7`,cy:`7.6`,r:`1.15`,fill:`currentColor`}),(0,Z.jsx)(`circle`,{cx:`17`,cy:`7.6`,r:`1.15`,fill:`currentColor`})]})}function Ar(){return(0,Z.jsxs)(`svg`,{viewBox:`0 0 24 24`,children:[(0,Z.jsx)(`path`,{d:`M7 13.5h9.5a3.5 3.5 0 0 0 .3-7 5 5 0 0 0-9.6 1.3A2.9 2.9 0 0 0 7 13.5z`,fill:`none`,stroke:`currentColor`,strokeWidth:`1.7`,strokeLinejoin:`round`}),(0,Z.jsx)(`path`,{d:`M8.5 16.5l-1 2.5M12.5 16.5l-1 2.5M16.5 16.5l-1 2.5`,stroke:`currentColor`,strokeWidth:`1.7`,strokeLinecap:`round`})]})}function jr(){return(0,Z.jsxs)(`svg`,{viewBox:`0 0 24 24`,children:[(0,Z.jsx)(`circle`,{cx:`12`,cy:`13`,r:`7.5`,fill:`none`,stroke:`currentColor`,strokeWidth:`1.7`}),(0,Z.jsx)(`path`,{d:`M12 13V9M10 3.5h4`,stroke:`currentColor`,strokeWidth:`1.7`,strokeLinecap:`round`})]})}function Mr(){return(0,Z.jsxs)(`svg`,{viewBox:`0 0 24 24`,children:[(0,Z.jsx)(`path`,{d:`M5 17.5c3-1 5-3.5 6-7m2 9c2.5-1.5 4.5-4.5 5-8`,fill:`none`,stroke:`currentColor`,strokeWidth:`1.7`,strokeLinecap:`round`}),(0,Z.jsx)(`path`,{d:`M15.5 3.8l.8 1.9 1.9.8-1.9.8-.8 1.9-.8-1.9-1.9-.8 1.9-.8zM6.5 6l.5 1.1 1.1.5-1.1.5-.5 1.1-.5-1.1L4.9 7.6 6 7.1z`,fill:`currentColor`})]})}function Nr(){return(0,Z.jsxs)(`svg`,{viewBox:`0 0 24 24`,children:[(0,Z.jsx)(`rect`,{x:`3.5`,y:`5`,width:`17`,height:`14`,rx:`2.6`,fill:`none`,stroke:`currentColor`,strokeWidth:`1.7`}),(0,Z.jsx)(`path`,{d:`M4 16.2l4.6-4.7 3.6 3.4 2.6-2.4 5.2 4.4`,fill:`none`,stroke:`currentColor`,strokeWidth:`1.7`,strokeLinejoin:`round`,strokeLinecap:`round`}),(0,Z.jsx)(`circle`,{cx:`15.6`,cy:`9.4`,r:`1.5`,fill:`currentColor`})]})}function Pr(){return(0,Z.jsxs)(`svg`,{viewBox:`0 0 24 24`,children:[(0,Z.jsx)(`path`,{d:`M12 8.4V7.2a2.1 2.1 0 1 0-2.1-2.1`,fill:`none`,stroke:`currentColor`,strokeWidth:`1.7`,strokeLinecap:`round`}),(0,Z.jsx)(`path`,{d:`M12 8.4l8 6.2a1.4 1.4 0 0 1-.9 2.5H4.9a1.4 1.4 0 0 1-.9-2.5z`,fill:`none`,stroke:`currentColor`,strokeWidth:`1.7`,strokeLinejoin:`round`})]})}var Fr={"zh-CN":{"brand.tagline":`Wet Denier Lab · 丝袜泼水实验`,"viewport.label":`三维丝袜泼水`,"loading.text":`正在准备丝袜与水...`,"loading.failed":`三维画面启动失败: {error}`,"loading.browsers":`请用最新版 Chrome / Safari / Edge 打开`,"language.menu":`语言`,"corner.photo":`拍照`,"corner.about":`制作说明`,"corner.sound":`声音`,"about.close":`关闭说明`,"about.madeBy":`制作`,"about.body":`点丝袜泼水, 看水花炸开、湿处透出皮肤、水珠挂住滑落。底栏切换泼水和视角; 「场景」里换地方, 「衣橱」里换姿势、款式、材质和花纹, 每种料子遇水的样子都不一样。`,"about.tech":`技术`,"about.techBody":`Three.js 实时渲染, 丝袜、水、场景和声音都由程序实时生成, 没有用一张图片`,"about.assets":`素材`,"about.assetsBefore":`腿型 MakeHuman (CC0) · 丝袜原型 punkduck (`,"about.assetsAfter":`, 已改编) · Three.js (MIT)`,"dock.label":`操作`,"dock.touchMode":`触控方式`,"dock.splash":`泼水`,"dock.view":`视角`,"dock.bucket":`一捧水`,"dock.slow":`慢动作`,"dock.dry":`擦干`,"dock.scenes":`场景`,"dock.wardrobe":`衣橱`,"key.space":`空格`,"zoom.in":`放大`,"zoom.out":`缩小`,"zoom.reset":`复位`,"hint.start":`点丝袜任意位置泼水 · 按住拖动连续浇`,"hint.viewMode":`视角模式: 拖动旋转 · 双指或滚轮缩放 · 轻点放大`,"hint.splashMode":`泼水模式: 点丝袜泼水 · 按住拖动连续浇`,"hint.slow":`慢动作 0.2× · 再泼一次看看水花`,"hint.copied":`链接已复制 · 别人打开就是这一双、这个姿势、场景和视角`,"photo.label":`照片`,"photo.alt":`雨丝截图`,"photo.save":`保存图片`,"photo.share":`复制这一双的链接`,"photo.close":`关闭`,"photo.tip.mobile":`长按图片可以保存`,"photo.tip.claude":`在图片上点右键, 选「图片另存为」`,"photo.tip.desktop":`点「保存图片」下载, 或在图片上点右键另存为`,"copy.prompt":`复制下面的链接, 别人打开就是这一双、这个姿势、场景和视角:`,"copy.ok":`好`,"scenes.label":`场景`,"scenes.backdrop":`底色`,"scenes.customBackdrop":`自选底色`,"scene.studio":`影棚`,"scene.bath":`浴室`,"scene.street":`夜雨街头`,"scene.pool":`泳池边`,"scene.studio.rain":`细雨`,"scene.bath.rain":`花洒`,"scene.street.rain":`夜雨`,"scene.pool.rain":`太阳雨`,"scene.studio.hint":`影棚: 干净的纸背景, 底色可以换, 适合拍照。`,"scene.bath.hint":`浴室: 「细雨」在这里是头顶的花洒, 湿地砖会映出腿的倒影。`,"scene.street.hint":`夜雨街头: 这里一直下着雨, 霓虹的光勾在丝袜上, 也映在路面上。`,"scene.pool.hint":`泳池边: 太阳底下, 水面的波光会晃到腿上。`,"backdrop.lilac":`浅紫`,"backdrop.sakura":`樱粉`,"backdrop.mint":`薄荷`,"backdrop.cream":`奶油`,"backdrop.sky":`天蓝`,"backdrop.dusk":`夜蓝`,"wardrobe.label":`衣橱`,"wardrobe.tabs":`衣橱分类`,"tab.pose":`姿势`,"tab.preset":`套装`,"tab.style":`款式`,"tab.color":`颜色`,"tab.material":`材质`,"tab.pattern":`花纹`,"tab.fun":`彩蛋`,"wardrobe.poseHint":`键盘数字键 1 到 7 也能换姿势。`,"wardrobe.funHint":`平时看不出来, 泼上水才显出来。选好以后往腿上泼水试试。`,"wardrobe.bareHint":`光腿没穿袜子, 这些选项用不上。`,"wardrobe.customColor":`自选颜色`,"wardrobe.materialHint":`{label}: {hint}。`,"wardrobe.materialHintOpaque":`{label}: {hint}。这种料子不透, 厚度不起作用。`,"wardrobe.target":`穿在哪条腿上`,"wardrobe.random":`随机一双`,"wardrobe.share":`复制链接`,"wardrobe.shareTitle":`把这一双连同姿势和场景生成一个链接`,"row.length":`长度`,"row.cuff":`袜口`,"row.garter":`吊带`,"row.toe":`袜尖`,"row.material":`材质`,"row.denier":`厚度`,"row.secret":`显形`,"row.wetColor":`变色`,"garter.off":`不要`,"garter.on":`要 (大腿袜)`,"toe.off":`无加固`,"toe.on":`加固 (丝袜)`,"target.both":`双腿`,"target.left":`左腿`,"target.right":`右腿`,"wetColor.none":`不变`,"wetColor.sakura":`变樱粉`,"wetColor.mist":`变雾蓝`,"wetColor.taro":`变香芋紫`,"wetColor.cherry":`变正红`,"pose.single":`单腿`,"pose.together":`并立`,"pose.step":`一前一后`,"pose.crossed":`交叉`,"pose.tiptoe":`踮脚`,"pose.point":`足尖点地`,"pose.pigeon":`内八`,"preset.classicBlack":`经典黑丝`,"preset.glossyNude":`油亮肉丝`,"preset.whiteOverKnee":`纯白齐膝`,"preset.blueStripes":`蓝白条纹`,"preset.schoolKnee":`学院及膝`,"preset.garterNet":`吊带网袜`,"preset.sakuraHearts":`樱粉爱心`,"preset.retroSeam":`复古后缝`,"preset.mismatched":`黑白不对称`,"preset.latexHigh":`漆皮长筒`,"preset.wetReveal":`遇水显形`,"preset.wetColor":`遇水变色`,"length.bare":`光腿`,"length.ankle":`短袜`,"length.crew":`中筒袜`,"length.knee":`及膝袜`,"length.over":`齐膝袜`,"length.thigh":`大腿袜`,"length.tights":`连裤袜`,"cuff.plain":`纯色宽边`,"cuff.lace":`蕾丝花边`,"cuff.stripes":`双条纹`,"cuff.rib":`罗纹口`,"cuff.bow":`蝴蝶结`,"material.sheer":`薄丝`,"material.matte":`哑光丝`,"material.gloss":`油亮`,"material.pearl":`珠光`,"material.velvet":`天鹅绒`,"material.cotton":`棉袜`,"material.latex":`漆皮`,"material.sheer.hint":`遇水变透`,"material.matte.hint":`柔雾质感`,"material.gloss.hint":`水珠更圆更滑`,"material.pearl.hint":`沾水更闪`,"material.velvet.hint":`遇水变深`,"material.cotton.hint":`吸水很快`,"material.latex.hint":`完全不吸水`,"pattern.none":`素面`,"pattern.dots":`波点`,"pattern.argyle":`菱格`,"pattern.net":`网袜`,"pattern.hoops":`横条纹`,"pattern.pins":`竖条纹`,"pattern.seam":`后中缝`,"pattern.hearts":`爱心`,"pattern.stars":`星星`,"pattern.lace":`全蕾丝`,"pattern.fade":`渐变`,"pattern.paws":`猫爪`,"secret.none":`无`,"secret.hearts":`藏爱心`,"secret.stars":`藏星星`,"secret.paws":`藏猫爪`,"secret.words":`藏雨丝`,"color.ink":`墨黑`,"color.smoke":`烟灰`,"color.ivory":`雪白`,"color.nude":`肤色`,"color.coffee":`咖啡`,"color.wine":`酒红`,"color.sakura":`樱粉`,"color.taro":`香芋紫`,"color.mist":`雾蓝`,"color.navy":`藏青`,"color.forest":`墨绿`,"color.cherry":`正红`},"en-US":{"brand.tagline":`Wet Denier Lab · a stocking splash experiment`,"viewport.label":`3D stocking splash`,"loading.text":`Getting the stockings and water ready...`,"loading.failed":`The 3D view failed to start: {error}`,"loading.browsers":`Please open it in the latest Chrome, Safari or Edge`,"language.menu":`Language`,"corner.photo":`Take a photo`,"corner.about":`About`,"corner.sound":`Sound`,"about.close":`Close`,"about.madeBy":`Made by`,"about.body":`Tap the stockings to splash them: watch the water burst, wet spots turn see-through, and beads cling and slide off. The bottom bar switches between splashing and moving the camera. Change the location under "Scenes", and the pose, style, fabric and pattern under "Closet". Every fabric reacts to water differently.`,"about.tech":`Tech`,"about.techBody":`Rendered live with Three.js. The stockings, water, scenes and sound are all generated in code, without a single image.`,"about.assets":`Assets`,"about.assetsBefore":`Legs: MakeHuman (CC0) · Stocking base: punkduck (`,"about.assetsAfter":`, adapted) · Three.js (MIT)`,"dock.label":`Controls`,"dock.touchMode":`Touch mode`,"dock.splash":`Splash`,"dock.view":`View`,"dock.bucket":`Bucket`,"dock.slow":`Slow`,"dock.dry":`Dry`,"dock.scenes":`Scenes`,"dock.wardrobe":`Closet`,"key.space":`Space`,"zoom.in":`Zoom in`,"zoom.out":`Zoom out`,"zoom.reset":`Reset`,"hint.start":`Tap the stockings to splash · press and drag to pour`,"hint.viewMode":`View mode: drag to orbit · pinch or scroll to zoom · tap to zoom in`,"hint.splashMode":`Splash mode: tap the stockings to splash · press and drag to pour`,"hint.slow":`Slow motion 0.2× · splash again and watch`,"hint.copied":`Link copied · it opens this pair, pose, scene and view`,"photo.label":`Photo`,"photo.alt":`Wet Denier Lab snapshot`,"photo.save":`Save image`,"photo.share":`Copy link to this pair`,"photo.close":`Close`,"photo.tip.mobile":`Long-press the image to save it`,"photo.tip.claude":`Right-click the image and choose "Save image as"`,"photo.tip.desktop":`Click "Save image" to download it, or right-click the image to save it`,"copy.prompt":`Copy the link below. Anyone who opens it sees this pair, pose, scene and view:`,"copy.ok":`OK`,"scenes.label":`Scenes`,"scenes.backdrop":`Color`,"scenes.customBackdrop":`Custom backdrop`,"scene.studio":`Studio`,"scene.bath":`Bathroom`,"scene.street":`Rainy street`,"scene.pool":`Poolside`,"scene.studio.rain":`Drizzle`,"scene.bath.rain":`Shower`,"scene.street.rain":`Rain`,"scene.pool.rain":`Sprinkle`,"scene.studio.hint":`Studio: a clean paper backdrop in a color of your choice, made for photos.`,"scene.bath.hint":`Bathroom: the rain button is the overhead shower here, and the wet tiles reflect the legs.`,"scene.street.hint":`Rainy street: it never stops raining here. Neon light catches on the stockings and the road.`,"scene.pool.hint":`Poolside: out in the sun, light glinting off the water dances across the legs.`,"backdrop.lilac":`Lilac`,"backdrop.sakura":`Sakura`,"backdrop.mint":`Mint`,"backdrop.cream":`Cream`,"backdrop.sky":`Sky`,"backdrop.dusk":`Dusk`,"wardrobe.label":`Closet`,"wardrobe.tabs":`Closet categories`,"tab.pose":`Pose`,"tab.preset":`Outfits`,"tab.style":`Style`,"tab.color":`Color`,"tab.material":`Fabric`,"tab.pattern":`Pattern`,"tab.fun":`Extras`,"wardrobe.poseHint":`Number keys 1 to 7 switch poses too.`,"wardrobe.funHint":`Invisible when dry, revealed by water. Pick one, then splash the legs.`,"wardrobe.bareHint":`Bare legs have no stockings, so these options don't apply.`,"wardrobe.customColor":`Custom color`,"wardrobe.materialHint":`{label}: {hint}.`,"wardrobe.materialHintOpaque":`{label}: {hint}. This fabric is opaque, so denier has no effect.`,"wardrobe.target":`Which leg to dress`,"wardrobe.random":`Random`,"wardrobe.share":`Copy link`,"wardrobe.shareTitle":`Make a link to this pair with its pose and scene`,"row.length":`Length`,"row.cuff":`Cuff`,"row.garter":`Garter`,"row.toe":`Toe`,"row.material":`Fabric`,"row.denier":`Denier`,"row.secret":`Reveal`,"row.wetColor":`If wet`,"garter.off":`None`,"garter.on":`Yes (thigh-highs)`,"toe.off":`Plain`,"toe.on":`Reinforced (hosiery)`,"target.both":`Both`,"target.left":`Left`,"target.right":`Right`,"wetColor.none":`No change`,"wetColor.sakura":`Turns pink`,"wetColor.mist":`Turns blue`,"wetColor.taro":`Turns purple`,"wetColor.cherry":`Turns red`,"pose.single":`One leg`,"pose.together":`Together`,"pose.step":`Step`,"pose.crossed":`Crossed`,"pose.tiptoe":`Tiptoe`,"pose.point":`Toe point`,"pose.pigeon":`Pigeon-toed`,"preset.classicBlack":`Classic black`,"preset.glossyNude":`Glossy nude`,"preset.whiteOverKnee":`White knee-length`,"preset.blueStripes":`Blue stripes`,"preset.schoolKnee":`School socks`,"preset.garterNet":`Garter fishnets`,"preset.sakuraHearts":`Pink hearts`,"preset.retroSeam":`Retro seam`,"preset.mismatched":`Black and white`,"preset.latexHigh":`Latex highs`,"preset.wetReveal":`Wet reveal`,"preset.wetColor":`Color change`,"length.bare":`Bare legs`,"length.ankle":`Ankle socks`,"length.crew":`Crew socks`,"length.knee":`Knee-highs`,"length.over":`Knee-length`,"length.thigh":`Thigh-highs`,"length.tights":`Tights`,"cuff.plain":`Plain band`,"cuff.lace":`Lace trim`,"cuff.stripes":`Twin stripes`,"cuff.rib":`Ribbed`,"cuff.bow":`Bow`,"material.sheer":`Sheer`,"material.matte":`Matte`,"material.gloss":`Glossy`,"material.pearl":`Pearl`,"material.velvet":`Velvet`,"material.cotton":`Cotton`,"material.latex":`Latex`,"material.sheer.hint":`turns see-through when wet`,"material.matte.hint":`a soft, misty finish`,"material.gloss.hint":`rounder, slicker beads`,"material.pearl.hint":`sparkles more when wet`,"material.velvet.hint":`darkens when wet`,"material.cotton.hint":`soaks water up fast`,"material.latex.hint":`doesn't absorb any water`,"pattern.none":`Plain`,"pattern.dots":`Polka dots`,"pattern.argyle":`Argyle`,"pattern.net":`Fishnet`,"pattern.hoops":`Hoops`,"pattern.pins":`Pinstripes`,"pattern.seam":`Back seam`,"pattern.hearts":`Hearts`,"pattern.stars":`Stars`,"pattern.lace":`All-over lace`,"pattern.fade":`Gradient`,"pattern.paws":`Cat paws`,"secret.none":`None`,"secret.hearts":`Hidden hearts`,"secret.stars":`Hidden stars`,"secret.paws":`Hidden paws`,"secret.words":`Hidden words`,"color.ink":`Ink`,"color.smoke":`Smoke`,"color.ivory":`Snow white`,"color.nude":`Nude`,"color.coffee":`Coffee`,"color.wine":`Wine`,"color.sakura":`Sakura pink`,"color.taro":`Taro purple`,"color.mist":`Mist blue`,"color.navy":`Navy`,"color.forest":`Forest green`,"color.cherry":`Cherry red`}};function Ir(e,t,n){let r=Fr[e][t];return n?r.replace(/\{(\w+)\}/g,(e,t)=>String(n[t]??e)):r}function Lr(){let e=X(z,e=>e.locale);return(t,n)=>Ir(e,t,n)}function Rr(){let e=X(z,e=>e.panels.about),t=Lr();return(0,Z.jsxs)(`section`,{id:`about`,className:`invisible fixed top-[calc(68px+var(--safe-t))] right-(--gutter-r) z-7 max-h-[calc(100vh-190px-var(--safe-t)-var(--safe-b))] w-[min(340px,calc(100vw-var(--gutter-l)-var(--gutter-r)))] [transform:translateY(-8px)] overflow-auto overscroll-contain rounded-[22px] border border-line bg-paper px-5 pt-5 pb-4 text-[13px] leading-[1.6] text-ink opacity-0 shadow-panel backdrop-blur-[20px] [transition:opacity_0.25s_ease,transform_0.25s_ease,visibility_0s_0.25s] supports-[max-height:100dvh]:max-h-[calc(100dvh-190px-var(--safe-t)-var(--safe-b))] about-open:visible about-open:[transform:none] about-open:opacity-100 about-open:[transition:opacity_0.25s_ease,transform_0.25s_ease] roomy:top-[84px] roomy:right-[calc(14px+var(--gutter-r))] roomy:max-h-[calc(100vh-210px)]`,role:`dialog`,"aria-label":t(`corner.about`),"aria-hidden":!e,children:[(0,Z.jsx)(`button`,{id:`aboutClose`,className:`absolute top-2.5 right-2.5 grid size-8.5 place-items-center rounded-[50%] text-ink-soft [&_svg]:size-5`,"aria-label":t(`about.close`),onClick:Y.closeAbout,children:(0,Z.jsx)(Er,{})}),(0,Z.jsxs)(`div`,{className:`pr-8.5`,children:[(0,Z.jsx)(`div`,{className:`font-logo text-[34px] leading-none tracking-[0.12em] text-ink-strong`,children:`雨丝`}),(0,Z.jsx)(`div`,{className:`mt-1.5 text-[12px] tracking-[0.08em] text-ink-soft`,children:t(`brand.tagline`)}),(0,Z.jsxs)(`div`,{className:`mt-2.5 inline-flex items-baseline gap-2 rounded-[999px] bg-accent-soft px-3 py-[5px] text-[12px] tracking-[0.06em] text-ink-soft`,children:[t(`about.madeBy`),` `,(0,Z.jsx)(`strong`,{className:`text-[14px] tracking-[0.04em] text-ink-strong`,children:`Newton Quan`})]})]}),(0,Z.jsx)(`p`,{className:`mx-0 mt-3.5 mb-0 text-pretty text-ink`,children:t(`about.body`)}),(0,Z.jsxs)(`dl`,{className:`mx-0 mt-3.5 mb-0 grid grid-cols-[auto_minmax(0,1fr)] gap-x-3 gap-y-1.5 text-[12.5px]`,children:[(0,Z.jsx)(`dt`,{className:`pt-px text-[11px] tracking-[0.16em] text-accent-deep`,children:t(`about.tech`)}),(0,Z.jsx)(`dd`,{className:`m-0 text-ink-soft`,children:t(`about.techBody`)}),(0,Z.jsx)(`dt`,{className:`pt-px text-[11px] tracking-[0.16em] text-accent-deep`,children:t(`about.assets`)}),(0,Z.jsxs)(`dd`,{className:`m-0 text-ink-soft`,children:[t(`about.assetsBefore`),(0,Z.jsx)(`a`,{className:`text-accent-deep underline-offset-2`,href:`https://creativecommons.org/licenses/by/3.0/`,target:`_blank`,rel:`noopener`,children:`CC BY 3.0`}),t(`about.assetsAfter`)]})]}),(0,Z.jsx)(`div`,{className:`mt-4 border-t border-t-hairline pt-3 text-[11px] tracking-[0.14em] text-ink-soft`,children:`© 2026 Newton Quan`})]})}function zr(){return(0,Z.jsxs)(`header`,{className:`pointer-events-none fixed top-[calc(16px+var(--safe-t))] left-[calc(4px+var(--gutter-l))] wide:left-[calc(8px+var(--gutter-l))] short:top-[calc(10px+var(--safe-t))] roomy:top-7.5 roomy:left-[calc(20px+var(--gutter-l))]`,children:[(0,Z.jsx)(`div`,{className:`font-logo text-[30px] leading-[1.1] tracking-[0.12em] text-ink-strong transition-[color] duration-300 ease-[ease] dim:text-white dim:[text-shadow:0_1px_12px_rgba(20,16,40,0.55)] short:text-[24px] roomy:text-[34px]`,children:`雨丝`}),(0,Z.jsx)(`div`,{className:`mt-[3px] text-[10px] tracking-[0.32em] text-ink-soft transition-[color] duration-300 ease-[ease] dim:text-[#fffc] short:hidden`,children:`WET DENIER LAB`})]})}var Br=({solid:e,large:t},n)=>[`inline-flex items-center justify-center whitespace-nowrap rounded-[999px] border no-underline`,`[transition:transform_0.12s,background_0.2s] active:[transform:scale(0.95)] hidden-attr:hidden`,t?`px-5 py-2.5 text-[13.5px]`:`px-3.5 py-[7px] text-[12.5px]`,e?`border-transparent bg-[linear-gradient(160deg,var(--accent),var(--accent-deep))] text-on-ink shadow-[0_6px_16px_var(--focus)]`:`border-hairline bg-chip text-ink`,n].filter(Boolean).join(` `);function Vr({solid:e,large:t,className:n,...r}){return(0,Z.jsx)(`button`,{className:Br({solid:e,large:t},n),...r})}function Hr({solid:e,large:t,className:n,...r}){return(0,Z.jsx)(`a`,{className:Br({solid:e,large:t},n),...r})}function Ur(){let e=X(z,e=>e.copyBox),t=Lr(),n=(0,L.useRef)(null);return(0,L.useEffect)(()=>{e?.open&&n.current&&(n.current.focus(),n.current.select())},[e]),e?(0,Z.jsxs)(`div`,{id:`copybox`,className:`fixed top-1/2 left-1/2 z-30 grid w-[min(420px,calc(100vw-32px))] [transform:translate(-50%,-50%)] gap-2.5 rounded-[18px] border border-line bg-paper p-4 text-[13px] shadow-panel hidden-attr:hidden`,hidden:!e.open,children:[(0,Z.jsx)(`span`,{children:t(`copy.prompt`)}),(0,Z.jsx)(`input`,{ref:n,className:`w-full rounded-[10px] border border-hairline bg-on-ink px-2.5 py-[9px] text-ink [font:12px/1.3_ui-monospace,Menlo,Consolas,monospace]`,readOnly:!0,value:e.url}),(0,Z.jsx)(Vr,{className:`[justify-self:end]`,onClick:Y.closeCopyBox,children:t(`copy.ok`)})]}):null}function Wr({small:e,className:t,...n}){return(0,Z.jsx)(`button`,{className:[`grid size-10.5 place-items-center rounded-[50%] border border-line bg-glass leading-none shadow-panel backdrop-blur-[14px]`,`[transition:transform_0.15s_ease,background_0.2s] active:[transform:scale(0.92)] [&_svg]:size-5.5`,`aria-expanded:border-ink aria-expanded:bg-ink aria-expanded:text-on-ink`,e?`text-[12px]`:`text-[20px]`,t].filter(Boolean).join(` `),...n})}function Gr(){let e=X(z,e=>e.locale),t=Lr(),[n,r]=(0,L.useState)(!1),i=(0,L.useRef)(null),a=(0,L.useRef)(null),o=()=>[...i.current?.querySelectorAll(`[role="menuitemradio"]`)??[]];(0,L.useEffect)(()=>{if(!n)return;o().find(e=>e.getAttribute(`aria-checked`)===`true`)?.focus();let e=e=>{i.current?.contains(e.target)||r(!1)};return document.addEventListener(`pointerdown`,e),()=>document.removeEventListener(`pointerdown`,e)},[n]);let s=()=>{r(!1),a.current?.focus()},c=e=>{z.set({locale:e}),s()};return(0,Z.jsxs)(`div`,{ref:i,className:`relative`,onKeyDown:n?e=>{if(e.key===`Escape`)e.stopPropagation(),s();else if(e.key===`ArrowDown`||e.key===`ArrowUp`){e.preventDefault(),e.stopPropagation();let t=o();t[(t.indexOf(document.activeElement)+(e.key===`ArrowDown`?1:-1)+t.length)%t.length]?.focus()}}:void 0,children:[(0,Z.jsx)(Wr,{ref:a,id:`langBtn`,"aria-label":t(`language.menu`),title:t(`language.menu`),"aria-haspopup":`menu`,"aria-expanded":n,"aria-controls":`langMenu`,onClick:()=>r(!n),children:(0,Z.jsx)(wr,{})}),(0,Z.jsx)(`div`,{id:`langMenu`,className:`absolute top-[calc(100%+8px)] right-0 z-8 grid min-w-[136px] gap-0.5 rounded-2xl border border-line bg-paper p-1.5 shadow-panel backdrop-blur-[20px] hidden-attr:hidden`,role:`menu`,"aria-label":t(`language.menu`),hidden:!n,children:le.map(({id:t,name:n})=>{let r=t===e;return(0,Z.jsx)(`button`,{role:`menuitemradio`,"aria-checked":r,lang:t,"data-locale":t,className:`rounded-[10px] px-3 py-2 text-left text-[13px] whitespace-nowrap [transition:background_0.2s] ${r?`bg-accent-soft font-semibold text-accent-deep`:`text-ink hover:bg-well`}`,onClick:()=>c(t),children:n},t)})})]})}function Kr(){let e=X(z,e=>e.panels.about),t=X(z,e=>e.soundOn),n=Lr();return(0,Z.jsxs)(`div`,{className:`fixed top-[calc(16px+var(--safe-t))] right-(--gutter-r) z-6 flex gap-2.5 short:top-[calc(10px+var(--safe-t))] roomy:top-[30px] roomy:right-[calc(14px+var(--gutter-r))]`,children:[(0,Z.jsx)(Wr,{id:`photoBtn`,"aria-label":n(`corner.photo`),onClick:Y.requestPhoto,children:(0,Z.jsx)(Sr,{})}),(0,Z.jsx)(Wr,{id:`aboutBtn`,"aria-label":n(`corner.about`),"aria-expanded":e,"aria-controls":`about`,onClick:Y.toggleAbout,children:(0,Z.jsx)(Cr,{})}),(0,Z.jsx)(Wr,{id:`sound`,"aria-label":n(`corner.sound`),"aria-pressed":t,onClick:Y.toggleSound,className:`[&_.mute]:hidden aria-[pressed=false]:[&_.mute]:inline aria-[pressed=false]:[&_.wave]:hidden`,children:(0,Z.jsx)(Tr,{})}),(0,Z.jsx)(Gr,{})]})}var qr=`relative z-1 grid min-w-0 flex-[1_1_0] justify-items-center gap-[3px] rounded-[14px] px-0.5 pt-[5px] pb-1 text-[11px] whitespace-nowrap text-ink-soft transition-[color] duration-250 ease-[ease] aria-checked:font-semibold max-[380px]:text-[10px] narrow-en:text-[10px] narrow-en:tracking-[-0.01em] narrow-en:max-[380px]:text-[9.5px] wide:flex-none wide:pt-[7px] wide:pb-[5px] short:flex-[1_1_0] short:pt-1 short:pb-[3px] [&_svg]:size-[22px] max-[380px]:[&_svg]:size-[21px] short:[&_svg]:size-5`,Jr=`relative grid min-w-0 flex-[1_1_0] justify-items-center gap-[3px] rounded-2xl px-0.5 pt-2 pb-1.5 text-[11px] whitespace-nowrap [transition:background_.2s,color_.2s,transform_.12s] max-[380px]:text-[10px] narrow-en:text-[10px] narrow-en:tracking-[-0.01em] narrow-en:max-[380px]:text-[9.5px] wide:w-[66px] wide:flex-none wide:text-[11.5px] short:w-auto short:rounded-xl short:pt-[5px] short:pb-1 short:text-[10.5px] [&_svg]:size-[23px] max-[380px]:[&_svg]:size-[21px] short:[&_svg]:size-5 fine-wide:after:absolute fine-wide:after:top-[3px] fine-wide:after:right-1 fine-wide:after:min-w-3.5 fine-wide:after:rounded-[5px] fine-wide:after:px-[3px] fine-wide:after:text-center fine-wide:after:font-ui fine-wide:after:text-[9px] fine-wide:after:leading-[14px] fine-wide:after:tracking-normal fine-wide:after:content-[attr(data-key)] [body.fine.wide.short_&]:after:hidden`,Yr=Jr+` text-ink active:transform-[scale(0.94)] aria-pressed:bg-accent-soft aria-pressed:text-accent fine-wide:after:bg-well fine-wide:after:text-ink-soft fine-wide:aria-pressed:after:bg-[#fff9] fine-wide:aria-pressed:after:text-accent`,Xr=Jr+` bg-[linear-gradient(160deg,var(--accent),var(--accent-deep))] text-on-ink shadow-[0_6px_16px_var(--focus)] active:transform-[scale(0.92)] fine-wide:after:bg-[#ffffff38] fine-wide:after:text-on-ink`;function Zr(){let e=X(z,e=>e.mode),t=X(z,e=>e.rain),n=X(z,e=>e.rainLabel),r=X(z,e=>e.slow),i=X(z,e=>e.panels.mat),a=X(z,e=>e.panels.scene),o=Lr();return(0,Z.jsxs)(`nav`,{className:`dock fixed bottom-[calc(18px+var(--safe-b))] left-1/2 flex w-[min(440px,calc(100vw-var(--gutter-l)-var(--gutter-r)))] transform-[translate(-50%)] gap-0.5 rounded-[22px] border border-line bg-glass p-1.5 shadow-panel backdrop-blur-[16px] wide:top-1/2 wide:bottom-auto wide:left-(--gutter-l) wide:w-auto wide:transform-[translateY(-50%)] wide:flex-col wide:gap-[3px] wide:p-[7px] short:top-auto short:bottom-[calc(8px+var(--safe-b))] short:grid short:transform-none short:grid-cols-[repeat(2,54px)] short:gap-0.5 short:rounded-[18px] short:p-[5px] roomy:left-[calc(14px+var(--gutter-l))]`,"aria-label":o(`dock.label`),children:[(0,Z.jsxs)(`div`,{className:`relative flex min-w-0 flex-[2_1_0] rounded-[17px] bg-well p-[3px] wide:flex-none wide:flex-col short:col-span-full short:flex-row narrow-en:max-[380px]:flex-[2.3_1_0]`,role:`radiogroup`,"aria-label":o(`dock.touchMode`),children:[(0,Z.jsx)(`span`,{className:`absolute top-[3px] bottom-[3px] left-[3px] w-[calc(50%-3px)] rounded-[14px] bg-glass-strong shadow-[0_2px_8px_#5c467829] transition-[transform] duration-320 ease-[cubic-bezier(0.3,0.8,0.25,1)] view-mode:transform-[translate(100%)] wide:right-[3px] wide:bottom-auto wide:h-[calc(50%-3px)] wide:w-auto wide-view-mode:transform-[translateY(100%)] short:right-auto short:bottom-[3px] short:h-auto short:w-[calc(50%-3px)] short-view-mode:transform-[translate(100%)]`,"aria-hidden":`true`}),(0,Z.jsxs)(`button`,{id:`modeWater`,className:qr+` aria-checked:text-accent`,role:`radio`,"aria-checked":e===`water`,onClick:()=>Y.setMode(`water`),children:[(0,Z.jsx)(Dr,{}),(0,Z.jsx)(`span`,{children:o(`dock.splash`)})]}),(0,Z.jsxs)(`button`,{id:`modeView`,className:qr+` aria-checked:text-ink-strong`,role:`radio`,"aria-checked":e===`view`,onClick:()=>Y.setMode(`view`),children:[(0,Z.jsx)(Or,{}),(0,Z.jsx)(`span`,{children:o(`dock.view`)})]})]}),(0,Z.jsx)(`span`,{className:`mx-[3px] my-[9px] flex-[0_0_1px] self-stretch bg-hairline wide:mx-[9px] wide:my-[3px] short:hidden`,"aria-hidden":`true`}),(0,Z.jsxs)(`button`,{id:`bucketBtn`,className:Xr,"data-key":o(`key.space`),onClick:Y.bucket,children:[(0,Z.jsx)(kr,{}),(0,Z.jsx)(`span`,{children:o(`dock.bucket`)})]}),(0,Z.jsxs)(`button`,{id:`rainBtn`,className:Yr,"aria-pressed":t,"data-key":`R`,onClick:Y.toggleRain,children:[(0,Z.jsx)(Ar,{}),(0,Z.jsx)(`span`,{children:o(n)})]}),(0,Z.jsxs)(`button`,{id:`slowBtn`,className:Yr,"aria-pressed":r,"data-key":`S`,onClick:Y.toggleSlow,children:[(0,Z.jsx)(jr,{}),(0,Z.jsx)(`span`,{children:o(`dock.slow`)})]}),(0,Z.jsxs)(`button`,{id:`dryBtn`,className:Yr,"data-key":`D`,onClick:Y.dry,children:[(0,Z.jsx)(Mr,{}),(0,Z.jsx)(`span`,{children:o(`dock.dry`)})]}),(0,Z.jsxs)(`button`,{id:`sceneBtn`,className:Yr,"aria-pressed":a,"data-key":`C`,onClick:Y.toggleScenes,children:[(0,Z.jsx)(Nr,{}),(0,Z.jsx)(`span`,{children:o(`dock.scenes`)})]}),(0,Z.jsxs)(`button`,{id:`matBtn`,className:Yr,"aria-pressed":i,"data-key":`W`,onClick:Y.toggleWardrobe,children:[(0,Z.jsx)(Pr,{}),(0,Z.jsx)(`span`,{children:o(`dock.wardrobe`)})]})]})}function Qr(){let e=X(z,e=>e.hint),t=Lr();return(0,Z.jsx)(`div`,{id:`hint`,className:`pointer-events-none fixed bottom-[calc(124px+var(--safe-b))] left-[var(--stage-x,50%)] w-max max-w-[calc(100vw-32px)] rounded-[999px] bg-glass-strong px-4 py-[9px] text-center text-[13px] shadow-panel [transition:opacity_.6s_ease,transform_.6s_ease] motion-reduce:[transition:none] wide:bottom-[calc(22px+var(--safe-b))] `+(e.hidden?`transform-[translate(-50%,8px)] opacity-0`:`transform-[translate(-50%)]`),children:t(e.key)})}function $r(){let e=X(z,e=>e.bootError),t=Lr();return(0,Z.jsx)(`div`,{id:`loading`,className:`pointer-events-none fixed inset-0 grid place-content-center justify-items-center gap-3.5 px-6 text-center text-[13px] text-ink-soft transition-opacity duration-600 ease-[ease] motion-reduce:[transition:none] ready:opacity-0 dim:text-[#fffc]`,children:e===null?(0,Z.jsxs)(Z.Fragment,{children:[(0,Z.jsx)(`span`,{className:`size-7.5 animate-spin rounded-[50%] border-2 border-accent-soft border-t-accent motion-reduce:[animation-duration:2.4s]`}),t(`loading.text`)]}):(0,Z.jsxs)(Z.Fragment,{children:[t(`loading.failed`,{error:e}),(0,Z.jsx)(`br`,{}),t(`loading.browsers`)]})})}var ei=e=>{e.target===e.currentTarget&&Y.closePhoto()};function ti(){let e=X(z,e=>e.photo),t=Lr();return(0,Z.jsxs)(`div`,{id:`photo`,className:`invisible fixed inset-0 z-20 grid grid-rows-[minmax(0,1fr)_auto] justify-items-center gap-3.5 bg-[#3a304a80] px-[18px] pt-[calc(18px+var(--safe-t))] pb-[calc(20px+var(--safe-b))] opacity-0 backdrop-blur-[10px] [transition:opacity_0.25s_ease,visibility_0s_0.25s] motion-reduce:[transition:none] photo-open:visible photo-open:opacity-100 photo-open:[transition:opacity_0.25s_ease]`,role:`dialog`,"aria-label":t(`photo.label`),"aria-hidden":!e.open,onClick:ei,children:[(0,Z.jsxs)(`figure`,{className:`m-0 grid min-h-0 grid-rows-[minmax(0,1fr)_auto] justify-items-center gap-2`,children:[(0,Z.jsx)(`img`,{id:`photoImg`,className:`max-h-full min-h-0 max-w-full rounded-2xl bg-stage shadow-[0_18px_50px_#281c3c66] select-auto [-webkit-touch-callout:default]`,alt:t(`photo.alt`),src:e.src??void 0}),(0,Z.jsx)(`figcaption`,{id:`photoTip`,className:`text-[12px] tracking-[0.08em] text-[#ffffffdb]`,children:t(e.tip)})]}),(0,Z.jsxs)(`div`,{className:`flex gap-2.5`,children:[(0,Z.jsx)(Hr,{id:`photoSave`,solid:!0,large:!0,download:`yusi.jpg`,href:e.src??void 0,hidden:e.saveHidden,children:t(`photo.save`)}),(0,Z.jsx)(Vr,{id:`photoShare`,large:!0,onClick:Y.share,children:t(`photo.share`)}),(0,Z.jsx)(Vr,{id:`photoClose`,large:!0,onClick:Y.closePhoto,children:t(`photo.close`)})]})]})}var ni=`sheet fixed bottom-[calc(98px+var(--safe-b))] left-1/2 grid w-[min(430px,calc(100vw-var(--gutter-l)-var(--gutter-r)))] rounded-[20px] border border-line bg-glass-strong px-3.5 py-3 opacity-0 shadow-panel backdrop-blur-[18px] invisible [transform:translate(-50%,12px)] [transition:opacity_0.25s_ease,transform_0.25s_ease,visibility_0s_0.25s] motion-reduce:[transition:none] wide:top-[calc(68px+var(--safe-t))] wide:right-(--gutter-r) wide:bottom-auto wide:left-auto wide:w-[min(336px,46vw)] wide:max-h-[calc(100dvh-80px-var(--safe-t))] wide:overflow-y-auto wide:overscroll-contain wide:[transform:translate(14px)] short:top-[calc(60px+var(--safe-t))] short:max-h-[calc(100dvh-68px-var(--safe-t))] roomy:pointer-events-auto roomy:static roomy:hidden roomy:max-h-none roomy:w-auto roomy:overflow-visible roomy:opacity-100 roomy:visible roomy:[transform:none] roomy:[transition:none]`,ri=[ni,`gap-2.5`,`scene-open:opacity-100 scene-open:visible scene-open:[transform:translate(-50%)] scene-open:[transition:opacity_0.25s_ease,transform_0.25s_ease]`,`wide-scene-open:[transform:none]`,`roomy-scene-open:grid roomy-scene-open:flex-none roomy-scene-open:[transition:opacity_0.25s_ease,transform_0.25s_ease]`].join(` `),ii=[ni,`gap-2`,`mat-open:opacity-100 mat-open:visible mat-open:[transform:translate(-50%)] mat-open:[transition:opacity_0.25s_ease,transform_0.25s_ease]`,`wide-mat-open:[transform:none]`,`roomy-mat-open:grid roomy-mat-open:min-h-0 roomy-mat-open:flex-[0_1_auto] roomy-mat-open:grid-rows-[auto_minmax(0,1fr)_auto]`,`roomy-mat-open:[transition:opacity_0.25s_ease,transform_0.25s_ease]`].join(` `),ai=`m-0 text-[12px] leading-[1.5] text-pretty text-ink-soft`,oi=`[scrollbar-width:none] [&::-webkit-scrollbar]:hidden`,si=`text-[12.5px] [transition:background_0.2s,color_0.2s,border-color_0.2s]`,ci=`h-[30px] w-[30px] rounded-[50%] border-2 border-on-ink p-0`,li=`shadow-[0_0_0_1px_var(--hairline)]`,ui=`shadow-[0_0_0_2px_var(--ink)]`,di=`cursor-default opacity-35`;function fi(e,t,n,r){return`${si} ${t?`${ci} [background:var(--c)] ${e?`text-on-ink ${ui}`:li}`:`rounded-[999px] border px-[11px] py-1.5 ${e?`border-ink bg-ink text-on-ink`:`border-hairline bg-chip`}`}${r?` ${di}`:n&&!e?` opacity-45`:``}`}function pi({group:e,options:t,selected:n,onPick:r,swatches:i,idle:a,disabled:o,children:s}){return(0,Z.jsxs)(`div`,{className:i?`flex flex-wrap gap-[9px]`:`flex flex-wrap gap-1.5`,"data-key":e,children:[t.map(({value:e,label:t,swatch:i,disabled:s})=>{let c=n!==void 0&&e===n,l=!!o||!!s;return(0,Z.jsx)(`button`,{"data-v":e,className:fi(c,!!i,!!a,l),disabled:l,style:i?{"--c":i.color}:void 0,"aria-label":i?.title,title:i?.title,onClick:()=>r(e),children:t},e)}),s]})}function mi({label:e,hidden:t,fit:n,children:r}){return(0,Z.jsxs)(`div`,{className:`grid ${n?`grid-cols-[minmax(38px,auto)_minmax(0,1fr)]`:`grid-cols-[38px_minmax(0,1fr)] en:grid-cols-[62px_minmax(0,1fr)]`} items-center gap-2 hidden-attr:hidden`,hidden:t,children:[(0,Z.jsx)(`span`,{className:`text-[12px] tracking-[0.06em] text-ink-soft`,children:e}),r]})}var hi=`flex gap-2 overflow-x-auto overscroll-contain ${oi} -m-[3px] p-[3px] roomy:m-0 roomy:grid roomy:grid-cols-4 roomy:overflow-visible roomy:p-0`,gi=`grid grid-cols-4 gap-2 overflow-visible overscroll-contain ${oi} -m-[3px] p-[3px]`,_i=`block aspect-[3/4] rounded-xl bg-well [transition:box-shadow_0.2s,transform_0.12s] group-active:[transform:scale(0.96)]`,vi=`w-[78px] short:w-[66px] roomy:w-full`,yi=`w-min roomy:w-auto`;function bi({group:e,items:t,layout:n,selected:r,onPick:i,canvasRef:a,onCardHover:o,onLeave:s}){return(0,Z.jsx)(`div`,{className:n===`row`?hi:gi,"data-key":e,onPointerOver:e=>{let t=e.target.closest(`.card`);t&&e.pointerType===`mouse`&&o&&o(t.dataset.v)},onPointerLeave:e=>{e.pointerType===`mouse`&&s&&s()},children:t.map(({value:e,label:t})=>{let o=e===r;return(0,Z.jsxs)(`button`,{className:`card group grid min-w-0 flex-none content-start justify-items-center gap-[5px] p-0 text-[11.5px] ${n===`row`?yi:``} ${o?`font-semibold text-ink-strong`:`text-ink-soft`}`,"data-v":e,onClick:()=>i(e),children:[(0,Z.jsx)(`canvas`,{className:`${_i} ${n===`row`?vi:`w-full`} ${o?`shadow-[0_0_0_2px_var(--accent)]`:`shadow-[0_0_0_1px_var(--hairline)]`}`,width:Gn.w,height:Gn.h,"aria-hidden":`true`,ref:t=>a(e,t)}),(0,Z.jsx)(`span`,{className:`w-full text-center leading-[1.3] text-balance`,children:t})]},e)})})}function xi({label:e,custom:t,onInput:n,disabled:r}){let[i,a]=(0,L.useState)(null);return t!==null&&t!==i&&a(t),(0,Z.jsx)(`label`,{className:`relative inline-block ${r?di:`cursor-pointer`} ${ci} ${t===null?`[background:var(--c,conic-gradient(#ff8fa8,#ffd38a,#9be0a8,#8fc4ff,#c9a3ff,#ff8fa8))] ${li}`:`[background:var(--c)] ${ui}`}`,title:e,"aria-label":e,style:i===null?void 0:{"--c":i},children:(0,Z.jsx)(`input`,{className:`absolute inset-0 h-full w-full p-0 opacity-0 [border:0] ${r?`cursor-default`:`cursor-pointer`}`,type:`color`,disabled:r,defaultValue:`#7fb9c9`,onInput:e=>n(e.currentTarget.value)})})}var Si=(e,t)=>{t&&(Kn.scenes[e]=t)};function Ci(){let{scene:e,backdrop:t}=X(z,e=>e.scenes),n=Lr(),r=Qe[t]?null:t,i=Ye.map(e=>({value:e,label:n(`scene.${e}`)})),a=Ze.map(e=>({value:e,label:``,swatch:{color:Qe[e].bottom,title:n(`backdrop.${e}`)}}));return(0,Z.jsxs)(`section`,{id:`scenes`,className:ri,"aria-label":n(`scenes.label`),children:[(0,Z.jsx)(bi,{group:`scene`,layout:`grid`,items:i,selected:e,onPick:Y.scene,canvasRef:Si}),(0,Z.jsx)(mi,{fit:!0,label:n(`scenes.backdrop`),hidden:e!==`studio`,children:(0,Z.jsx)(pi,{group:`backdrop`,options:a,selected:t,onPick:Y.backdrop,swatches:!0,children:(0,Z.jsx)(xi,{label:n(`scenes.customBackdrop`),custom:r,onInput:Y.backdrop})})}),(0,Z.jsx)(`p`,{className:ai,children:Xe[e]?n(`scene.${e}.hint`):``})]})}var wi=[[`pose`,`tab.pose`],[`preset`,`tab.preset`],[`style`,`tab.style`],[`color`,`tab.color`],[`material`,`tab.material`],[`pattern`,`tab.pattern`],[`fun`,`tab.fun`]],Ti=e=>!!me[e],Ei=Ve.map(e=>[e,`pose.${e}`]),Di=Ce.map(e=>[e,`length.${e}`]),Oi=Te.map(e=>[e,`cuff.${e}`]),ki=[[`0`,`garter.off`],[`1`,`garter.on`]],Ai=e=>e.pattern!==`net`&&!Ee[e.material].minDenier,ji=[[`0`,`toe.off`],[`1`,`toe.on`]],Mi=De.map(e=>[e,`material.${e}`]),Ni=ke.map(e=>({value:String(e),label:e+`D`})),Pi=je.map(e=>[e,`pattern.${e}`]),Fi=Ne.map(e=>[e,`secret.${e}`]),Ii=[[``,`wetColor.none`],[`sakura`,`wetColor.sakura`],[`mist`,`wetColor.mist`],[`taro`,`wetColor.taro`],[`cherry`,`wetColor.cherry`]],Li=[[`-1`,`target.both`],[`0`,`target.left`],[`1`,`target.right`]],Ri=(e,t)=>{t&&(Kn.presets[Number(e)]=t)},zi=e=>Y.preset(Number(e)),Bi=e=>Y.previewPreset(Number(e)),Vi=()=>Y.previewPreset(null);function Hi(){let{tab:e,spec:t,pose:n,target:r,solo:i}=X(z,e=>e.wardrobe),a=(0,L.useRef)(null),o=(0,L.useRef)(e);(0,L.useEffect)(()=>{o.current!==e&&(o.current=e,a.current?.querySelector(`[aria-selected="true"]`)?.scrollIntoView?.({block:`nearest`,inline:`nearest`}))},[e]);let s=Lr(),c=e=>e.map(([e,t])=>({value:e,label:s(t)})),l=he.map(e=>({value:e,label:``,swatch:{color:me[e].dye,title:s(`color.${e}`)}})),u=Ie.map((e,t)=>({value:String(t),label:s(`preset.${e.id}`)})),d=t?Ee[t.material]:null,f=t?.length===`bare`,p=(e,t,n,r)=>(0,Z.jsx)(pi,{group:e,options:t,selected:n,idle:r,disabled:f&&e!==`length`,onPick:t=>Y.wearChip(e,t)}),m=f&&(0,Z.jsx)(`p`,{className:`m-0 text-[12px] leading-[1.5] text-pretty text-ink-soft`,children:s(`wardrobe.bareHint`)}),h=!!d&&!Oe(d),g=c(Pi).map(e=>e.value===`seam`?{...e,disabled:h}:e),_={pose:(0,Z.jsxs)(Z.Fragment,{children:[(0,Z.jsx)(pi,{group:`pose`,options:c(Ei),selected:t?n:void 0,onPick:Y.pose}),(0,Z.jsx)(`p`,{className:`${ai} hidden fine:block`,children:s(`wardrobe.poseHint`)})]}),preset:(0,Z.jsx)(bi,{group:`preset`,layout:`row`,items:u,onPick:zi,canvasRef:Ri,onCardHover:Bi,onLeave:Vi}),style:(0,Z.jsxs)(Z.Fragment,{children:[(0,Z.jsx)(mi,{label:s(`row.length`),children:p(`length`,c(Di),t?.length)}),(0,Z.jsx)(mi,{label:s(`row.cuff`),children:p(`cuff`,c(Oi),t?.cuff,t?.length===`tights`)}),(0,Z.jsx)(mi,{label:s(`row.garter`),children:p(`garter`,c(ki),t?t.garter?`1`:`0`:void 0,!!t&&t.length!==`thigh`)}),(0,Z.jsx)(mi,{label:s(`row.toe`),children:p(`toe`,c(ji),t?t.toe?`1`:`0`:void 0,!!t&&!Ai(t))}),m]}),color:(0,Z.jsxs)(Z.Fragment,{children:[(0,Z.jsx)(pi,{group:`color`,options:l,selected:t?.color,disabled:f,onPick:e=>Y.wearChip(`color`,e),swatches:!0,children:(0,Z.jsx)(xi,{label:s(`wardrobe.customColor`),custom:t&&!Ti(t.color)?t.color:null,disabled:f,onInput:Y.wearColor})}),m]}),material:(0,Z.jsxs)(Z.Fragment,{children:[(0,Z.jsx)(mi,{label:s(`row.material`),children:p(`material`,c(Mi),t?.material)}),(0,Z.jsx)(mi,{label:s(`row.denier`),children:p(`denier`,Ni,t?String(t.denier):void 0,!!d&&d.minDenier>0)}),m||(0,Z.jsx)(`p`,{className:`m-0 text-[12px] leading-[1.5] text-pretty text-ink-soft`,children:d&&s(d.minDenier?`wardrobe.materialHintOpaque`:`wardrobe.materialHint`,{label:s(`material.${t.material}`),hint:s(`material.${t.material}.hint`)})})]}),pattern:(0,Z.jsxs)(Z.Fragment,{children:[p(`pattern`,g,t?.pattern),m]}),fun:(0,Z.jsxs)(Z.Fragment,{children:[(0,Z.jsx)(mi,{label:s(`row.secret`),children:p(`secret`,c(Fi),t?.secret)}),(0,Z.jsx)(mi,{label:s(`row.wetColor`),children:p(`wetColor`,c(Ii),t?t.wetColor||``:void 0)}),m||(0,Z.jsx)(`p`,{className:`m-0 text-[12px] leading-[1.5] text-pretty text-ink-soft`,children:s(`wardrobe.funHint`)})]})},v=t?String(i?-1:r):void 0;return(0,Z.jsxs)(`section`,{id:`materials`,className:ii,"aria-label":s(`wardrobe.label`),children:[(0,Z.jsx)(`div`,{className:`-mx-1 -mt-0.5 mb-0 flex justify-between gap-0 overflow-x-auto overscroll-contain px-0.5 ${oi}`,role:`tablist`,"aria-label":s(`wardrobe.tabs`),ref:a,children:wi.map(([t,n])=>(0,Z.jsx)(`button`,{className:`relative flex-none rounded-xl px-2 pt-[7px] pb-2 text-[13px] tracking-[0.04em] [transition:color_0.2s] en:px-1 en:text-[12.5px] en:tracking-normal ${t===e?`font-semibold text-ink-strong after:absolute after:right-2 after:bottom-0.5 after:left-2 after:h-0.5 after:rounded-[2px] after:bg-accent after:content-[''] en:after:right-1 en:after:left-1`:`text-ink-soft`}`,role:`tab`,"data-tab":t,"aria-selected":t===e,onClick:()=>Y.showTab(t),children:s(n)},t))}),(0,Z.jsx)(`div`,{className:`max-h-[min(34vh,250px)] min-h-[118px] overflow-y-auto overscroll-contain py-0.5 wide:max-h-none roomy:-mx-[3px] roomy:min-h-0 roomy:overflow-y-auto roomy:px-[3px]`,children:wi.map(([t])=>(0,Z.jsx)(`div`,{className:`grid [align-content:start] gap-[9px] hidden-attr:hidden`,"data-pane":t,role:`tabpanel`,hidden:t!==e,children:_[t]},t))}),(0,Z.jsxs)(`div`,{className:`flex flex-wrap items-center justify-between gap-x-2.5 gap-y-2 border-t border-t-hairline pt-2 narrow-en:gap-x-1.5`,children:[(0,Z.jsx)(`div`,{className:`flex rounded-[999px] bg-well p-0.5 ${e===`pose`||i?`invisible`:``}`,"data-key":`target`,role:`radiogroup`,"aria-label":s(`wardrobe.target`),children:Li.map(([e,n])=>{let r=e===v;return(0,Z.jsx)(`button`,{"data-v":e,role:`radio`,className:`rounded-[999px] px-3 py-[5px] text-[12.5px] whitespace-nowrap [transition:background_0.2s,color_0.2s] wide:px-[9px] narrow-en:px-2 narrow-en:text-[12px] ${r?`bg-glass-strong font-semibold text-ink-strong shadow-[0_1px_4px_#5c467829]`:`text-ink-soft`}`,"aria-checked":t?r:void 0,onClick:()=>Y.target(Number(e)),children:s(n)},e)})}),(0,Z.jsxs)(`div`,{className:`flex gap-[7px] narrow-en:gap-1.5`,children:[(0,Z.jsx)(Vr,{id:`randomBtn`,className:`wide:px-[11px] narrow-en:px-2.5 narrow-en:text-[12px]`,onClick:Y.random,children:s(`wardrobe.random`)}),(0,Z.jsx)(Vr,{id:`shareBtn`,className:`wide:px-[11px] narrow-en:px-2.5 narrow-en:text-[12px]`,title:s(`wardrobe.shareTitle`),onClick:Y.share,children:s(`wardrobe.share`)})]})]})]})}function Ui(){return(0,Z.jsxs)(`aside`,{className:`side contents roomy:pointer-events-none roomy:fixed roomy:top-[84px] roomy:right-[calc(14px+var(--gutter-r))] roomy:bottom-[22px] roomy:z-4 roomy:flex roomy:w-[344px] roomy:flex-col roomy:gap-3`,children:[(0,Z.jsx)(Ci,{}),(0,Z.jsx)(Hi,{})]})}var Wi=/iP(hone|ad|od)/.test(navigator.userAgent)||navigator.platform===`MacIntel`&&navigator.maxTouchPoints>1;function Gi(){let e=new ArrayBuffer(4044),t=new DataView(e),n=(e,n)=>{for(let r=0;r<n.length;r++)t.setUint8(e+r,n.charCodeAt(r))};return n(0,`RIFF`),t.setUint32(4,4036,!0),n(8,`WAVE`),n(12,`fmt `),t.setUint32(16,16,!0),t.setUint16(20,1,!0),t.setUint16(22,1,!0),t.setUint32(24,8e3,!0),t.setUint32(28,8e3,!0),t.setUint16(32,1,!0),t.setUint16(34,8,!0),n(36,`data`),t.setUint32(40,4e3,!0),new Uint8Array(e,44).fill(128),URL.createObjectURL(new Blob([e],{type:`audio/wav`}))}var Ki=(e,t)=>e+Math.random()*(t-e),qi=class{constructor(){this.ctx=null,this.enabled=!0,this.lastSplash=-1,this.lastEnergy=0,this.lastDrip=-1,this.silentEl=null,this.scene=`studio`,this.raining=!1,this.beds=null,this.dripTimer=0,this.seed=12345}get running(){return!!this.ctx&&this.ctx.state===`running`}_session(e){try{navigator.audioSession&&(navigator.audioSession.type=e?`playback`:`auto`)}catch{}if(Wi&&!navigator.audioSession)try{e?(this.silentEl||(this.silentEl=new Audio(Gi()),this.silentEl.loop=!0,this.silentEl.setAttribute(`playsinline`,``)),this.silentEl.paused&&this.silentEl.play().catch(()=>{})):this.silentEl&&this.silentEl.pause()}catch{}}unlock(){if(this.enabled&&this._session(!0),this.ctx||this._create(),this.ctx&&this.ctx.state!==`running`){this.ctx.resume().catch(()=>{});try{let e=this.ctx.createBufferSource();e.buffer=this.ctx.createBuffer(1,1,this.ctx.sampleRate),e.connect(this.ctx.destination),e.start(0)}catch{}}}_create(e){let t=window.AudioContext||window.webkitAudioContext;if(!t&&!e)return;let n=this.ctx=e||new t,r=n.sampleRate;this.master=n.createGain(),this.master.gain.value=this.enabled?.9:0;let i=n.createDynamicsCompressor();i.threshold.value=-14,i.ratio.value=4,i.attack.value=.002,i.release.value=.12,this.master.connect(i).connect(n.destination);let a=Math.floor(r*2);this.noise=n.createBuffer(1,a,r);let o=this.noise.getChannelData(0);for(let e=0;e<a;e++)o[e]=Math.random()*2-1;this.dust=n.createBuffer(1,a,r);let s=this.dust.getChannelData(0);for(let e=0;e<a;e++)if(Math.random()<1100/r){let t=(Math.random()<.5?-1:1)*Math.random()**1.8,n=.55+Math.random()*.3;for(let r=0,i=t;r<40&&e+r<a;r++,i*=-n)s[e+r]+=i}this.verb=null;try{let e=Math.floor(r*.9),t=n.createBuffer(2,e,r);for(let n=0;n<2;n++){let i=t.getChannelData(n),a=0;for(let t=0;t<e;t++){let e=t/r,n=.25+Math.min(1,e/.6)*.7;a+=(Math.random()*2-1-a)*(1-n),i[t]=e<.007?0:a*Math.exp(-e/.22)*.9}}this.verb=n.createConvolver(),this.verb.normalize=!0,this.verb.buffer=t,this.verbIn=n.createGain(),this.verbIn.gain.value=.2,this.verbIn.connect(this.verb).connect(this.master)}catch{this.verb=null,this.verbIn=void 0}this.rainGain=n.createGain(),this.rainGain.gain.value=0;let c=n.createBufferSource();c.buffer=this.noise,c.loop=!0;let l=n.createBiquadFilter();l.type=`highpass`,l.frequency.value=1800;let u=n.createBiquadFilter();u.type=`lowpass`,u.frequency.value=7e3;let d=n.createGain();d.gain.value=.55,c.connect(l).connect(u).connect(d).connect(this.rainGain);let f=n.createBufferSource();f.buffer=this.dust,f.loop=!0,f.playbackRate.value=.85;let p=n.createBiquadFilter();p.type=`bandpass`,p.frequency.value=3200,p.Q.value=.5,f.connect(p).connect(this.rainGain),this.rainGain.connect(this.master),this.verbIn&&this.rainGain.connect(this.verbIn),c.start(),f.start();let m=(e,t,r,i,a=1)=>{let o=n.createBufferSource();o.buffer=e,o.loop=!0,o.playbackRate.value=a;let s=n.createBiquadFilter();s.type=t,s.frequency.value=r,s.Q.value=i;let c=n.createGain();return c.gain.value=0,o.connect(s).connect(c).connect(this.master),o.start(),c},h=(e,t,r)=>{let i=n.createOscillator(),a=n.createGain();i.frequency.value=t,a.gain.value=r,i.connect(a).connect(e.gain),i.start()};this.beds={street:m(this.noise,`lowpass`,170,.4,.5),pool:m(this.noise,`bandpass`,620,.8,.7),bath:m(this.noise,`bandpass`,240,.5,.6)},this.bedSwell={street:n.createGain(),pool:n.createGain()};for(let e of[`street`,`pool`])this.beds[e].disconnect(),this.beds[e].connect(this.bedSwell[e]).connect(this.master),this.bedSwell[e].gain.value=.6;h(this.bedSwell.street,.07,.3),h(this.bedSwell.pool,.23,.4),this.setScene(this.scene)}setScene(e){if(this.scene=e,clearTimeout(this.dripTimer),!this.ctx)return;let t=this.ctx.currentTime,n={street:.05,pool:.035,bath:.012};for(let r of Object.keys(this.beds))this.beds[r].gain.setTargetAtTime(r===e?n[r]:0,t,.6);this.verbIn&&this.verbIn.gain.setTargetAtTime(e===`bath`?.5:e===`street`?.12:.2,t,.3),this.setRain(this.raining),e===`bath`&&this._tapDrip()}_rand(){return this.seed=Math.imul(this.seed,1664525)+1013904223|0,(this.seed>>>8)/16777216}_tapDrip(){this.dripTimer=setTimeout(()=>{if(this.scene===`bath`){if(this.running&&this.enabled&&!document.hidden){let e=this.ctx.currentTime+.01,t=this._voice(-.35,1.6),n=700+this._rand()*500;this._bloop(t,e,n,.045,.07),this._rand()<.5&&this._bloop(t,e+.09+this._rand()*.05,n*1.3,.02,.05)}this._tapDrip()}},2600+this._rand()*4200)}setEnabled(e){this.enabled=e,this._session(e),this.master&&this.master.gain.setTargetAtTime(e?.9:0,this.ctx.currentTime,.05)}setRain(e){this.raining=e,this.ctx&&this.rainGain.gain.setTargetAtTime(e?this.scene===`bath`?.11:.075:0,this.ctx.currentTime,.4)}_voice(e,t=1){let n=this.ctx,r=n.createGain(),i=r;if(n.createStereoPanner){let t=n.createStereoPanner();t.pan.value=Math.max(-.8,Math.min(.8,e)),r.connect(t),i=t}if(i.connect(this.master),this.verbIn&&t>0){if(t===1)i.connect(this.verbIn);else{let e=n.createGain();e.gain.value=t,i.connect(e).connect(this.verbIn)}}return r}_env(e,t,n,r,i){e.gain.setValueAtTime(1e-4,t),e.gain.exponentialRampToValueAtTime(n,t+r),e.gain.exponentialRampToValueAtTime(1e-4,t+r+i)}_burst(e,t,{buf:n,type:r=`bandpass`,freq:i,q:a=.7,gain:o,attack:s=.002,decay:c,lp:l=0}){let u=this.ctx,d=u.createBufferSource();d.buffer=n||this.noise;let f=u.createBiquadFilter();f.type=r,f.frequency.value=i,f.Q.value=a;let p=u.createGain();this._env(p,t,o,s,c);let m=d.connect(f);if(l){let e=u.createBiquadFilter();e.type=`lowpass`,e.frequency.value=l,m=m.connect(e)}m.connect(p).connect(e),d.start(t,Math.random()*1.5,s+c+.05)}_bloop(e,t,n,r,i){let a=this.ctx,o=a.createOscillator(),s=a.createGain();o.type=`sine`,o.frequency.setValueAtTime(n,t),o.frequency.exponentialRampToValueAtTime(n*Ki(1.45,1.9),t+i),this._env(s,t,r,.003,i),o.connect(s).connect(e),o.start(t),o.stop(t+i+.03)}_thump(e,t,n){let r=this.ctx,i=r.createOscillator(),a=r.createGain();i.type=`sine`,i.frequency.setValueAtTime(Ki(150,190),t),i.frequency.exponentialRampToValueAtTime(62,t+.09),this._env(a,t,n,.004,.1),i.connect(a).connect(e),i.start(t),i.stop(t+.14)}splash(e,t=0){if(!this.ctx||!this.enabled)return;let n=this.ctx.currentTime,r=e>.15&&e>this.lastEnergy*3;if(n-this.lastSplash<.05&&!r)return;let i=r||n-this.lastSplash>.35;this.lastSplash=n,this.lastEnergy=e;let a=Math.min(1,e)*(i?1:.7),o=n+.004,s=this._voice(t+Ki(-.08,.08));this._burst(s,o,{freq:Ki(650,1050),q:.8,gain:.16+a*.38,attack:.0015,decay:.05+a*.1,lp:4200}),this._burst(s,o+.002,{type:`highpass`,freq:2600,q:.5,gain:.05+a*.12,attack:.001,decay:.03+a*.04}),a>.18&&this._thump(s,o,.08+a*.22),this._burst(s,o+.006,{buf:this.dust,type:`highpass`,freq:Ki(1900,2600),q:.6,gain:.12+a*.5,attack:.008,decay:.12+a*.32});let c=Math.min(6,1+Math.floor(a*5+Math.random()));for(let e=0;e<c;e++){let e=Ki(480,1500)*(1.15-a*.35*Math.random());this._bloop(s,o+.012+Math.random()**1.6*(.06+a*.16),e,Ki(.025,.05)+a*.035,Ki(.035,.09))}a>.12&&this._burst(s,o+.03,{freq:Ki(5500,7500),q:.6,gain:.02+a*.05,attack:.05,decay:.35+a*.5})}drip(e=.5,t=0){if(!this.ctx||!this.enabled)return;let n=this.ctx.currentTime;if(n-this.lastDrip<.06)return;this.lastDrip=n;let r=n+.003,i=this._voice(t,1.4);this._burst(i,r,{type:`highpass`,freq:2400,q:.7,gain:.025+e*.04,attack:.001,decay:.025}),this._bloop(i,r+.004,Ki(900,1900)-e*300,.035+e*.05,Ki(.05,.1)),Math.random()<.35&&this._bloop(i,r+Ki(.02,.07),Ki(1400,2600),.015+e*.02,.04)}};function Ji(e,t,n,r=[]){let i=Float32Array.from(new Set(n.map(Math.fround))).sort(),a=Object.keys(e),o=e.position,s=o.array.length/o.itemSize,c=Object.fromEntries(a.map(e=>[e,[]])),l=[],u=s,d=e=>e<s?o.array[e*3+1]:l[e-s],f=e=>{let t=0,n=i.length;for(;t<n;){let r=t+n>>1;i[r]>e?n=r:t=r+1}return t},p=new Map,m=(t,n,o)=>{let f=(t*2097152+n)*1024+o,m=p.get(f);if(m!==void 0)return m;let h=i[o],g=(h-d(t))/(d(n)-d(t));for(let i of a){let a=e[i].itemSize,o=c[i],s=o.length;for(let r=0;r<a;r++){let s=e[i].array[t*a+r];o.push(s+g*(e[i].array[n*a+r]-s))}if(r.includes(i)){let e=Math.hypot(...o.slice(s))||1;for(let t=s;t<o.length;t++)o[t]/=e}}return c.position[(u-s)*3+1]=h,l.push(h),p.set(f,u),u++},h=[];for(let e=0;e<t.length;e+=3){let n=[t[e],t[e+1],t[e+2]],r=[0,1,2].sort((e,t)=>d(n[e])-d(n[t])||e-t),[a,o,s]=r.map(e=>n[e]),c=d(o),l=f(d(a));if(l>=i.length||i[l]>=d(s)){h.push(...n);continue}let u=[a],p=[a],g=!1;for(let e=l;e<i.length&&i[e]<d(s);e++)u.push(m(a,s,e)),!g&&i[e]>=c&&(p.push(o),g=!0,i[e]===c)||p.push(g?m(o,s,e):m(a,o,e));g||p.push(o),u.push(s),p.push(s);let _=(r[1]-r[0]+3)%3==1;for(let e=0,t=0;e<u.length-1||t<p.length-1;){let n=e===u.length-1||t<p.length-1&&d(p[t+1])<=d(u[e+1]),r=n?p[t+1]:u[e+1];u[e]!==p[t]&&r!==u[e]&&r!==p[t]&&h.push(u[e],_?p[t]:r,_?r:p[t]),n?t++:e++}}let g={};for(let t of a){let n=new Float32Array(u*e[t].itemSize);n.set(e[t].array),n.set(c[t],s*e[t].itemSize),g[t]=n}return{attributes:g,idx:Uint32Array.from(h)}}function Yi(e){let t=e.length/3,n=new Int32Array(t),r=new Map;for(let i=0;i<t;i++){let t=Math.round(e[i*3]*1e5)+`,`+Math.round(e[i*3+1]*1e5)+`,`+Math.round(e[i*3+2]*1e5),a=r.get(t);a===void 0&&(a=i,r.set(t,i)),n[i]=a}return n}function Xi(e,t,n){let r=new Float64Array(e.length),i=new Float32Array(e.length);for(let i=0;i<t.length;i+=3){let a=t[i],o=t[i+1],s=t[i+2],c=e[a*3],l=e[a*3+1],u=e[a*3+2],d=e[o*3]-c,f=e[o*3+1]-l,p=e[o*3+2]-u,m=e[s*3]-c,h=e[s*3+1]-l,g=e[s*3+2]-u,_=f*g-p*h,v=p*m-d*g,y=d*h-f*m;for(let e of[n[a],n[o],n[s]])r[e*3]+=_,r[e*3+1]+=v,r[e*3+2]+=y}for(let e=0;e<i.length/3;e++){let t=n[e]*3,a=r[t],o=r[t+1],s=r[t+2],c=Math.hypot(a,o,s)||1;i[e*3]=a/c,i[e*3+1]=o/c,i[e*3+2]=s/c}return i}function Zi(e,t,n,r=Yi(e)){let i=Xi(e,n,r),a=new k;return a.setAttribute(`position`,new N(e,3)),a.setAttribute(`normal`,new N(i,3)),t&&a.setAttribute(`uv`,new N(t,2)),a.setIndex(new N(n,1)),a.computeBoundingSphere(),a.computeBoundingBox(),a}function Qi(e,t,n){let r=Yi(e),i=Xi(e,n,r),a=e.length/3,o=new Map,s=new Float32Array(e.length+n.length*3),c=t?new Float32Array(t.length+n.length*2):null;s.set(e),c&&c.set(t);let l=a,u=.75;function d(n,a){let d=n<a?n*2097152+a:a*2097152+n,f=o.get(d);if(f!==void 0)return f;let p=r[n],m=r[a];p>m&&([p,m]=[m,p]);let h=l++;for(let t=0;t<3;t++){let n=e[p*3+t],r=e[m*3+t];s[h*3+t]=(n+r)/2}let g=s[h*3],_=s[h*3+1],v=s[h*3+2],y=0,b=0,x=0;for(let t of[p,m]){let n=i[t*3],r=i[t*3+1],a=i[t*3+2],o=(g-e[t*3])*n+(_-e[t*3+1])*r+(v-e[t*3+2])*a;y+=(g-o*n)/2,b+=(_-o*r)/2,x+=(v-o*a)/2}return s[h*3]=.25*g+u*y,s[h*3+1]=.25*_+u*b,s[h*3+2]=.25*v+u*x,c&&(c[h*2]=(t[n*2]+t[a*2])/2,c[h*2+1]=(t[n*2+1]+t[a*2+1])/2),o.set(d,h),h}let f=new Uint32Array(n.length*4);for(let e=0,t=0;e<n.length;e+=3){let r=n[e],i=n[e+1],a=n[e+2],o=d(r,i),s=d(i,a),c=d(a,r);f.set([r,o,c,i,s,o,a,c,s,o,s,c],t),t+=12}return{pos:s.slice(0,l*3),uv:c?c.slice(0,l*2):null,idx:f}}function $i(e,t,n,r,i){let a=e.length/3,o=new Uint8Array(a),s=new Set,c=(e,t)=>(e=r[e],t=r[t],e<t?e*2097152+t:t*2097152+e);for(let t=0;t<a;t++){let r=e[t*3],a=e[t*3+1],l=e[t*3+2];Math.min(n[r*3+1],n[a*3+1],n[l*3+1])<i&&(o[t]=1,s.add(c(r,a)),s.add(c(a,l)),s.add(c(l,r)))}let l=[];for(let n=0;n<a;n++){let r=n*12,i=e[n*3],a=e[n*3+1],u=e[n*3+2],d=t[r+1],f=t[r+2],p=t[r+4],m=s.has(c(i,a)),h=s.has(c(a,u)),g=s.has(c(u,i)),_=Number(m)+Number(h)+Number(g);if(o[n]||_===3)for(let e=0;e<12;e++)l.push(t[r+e]);else _===0?l.push(i,a,u):_===1?m?l.push(i,d,u,d,a,u):h?l.push(a,p,i,p,u,i):l.push(u,f,a,f,i,a):m?h?l.push(a,p,d,p,u,d,u,i,d):l.push(i,d,f,d,a,f,a,u,f):l.push(u,f,p,f,i,p,i,a,p)}return new Uint32Array(l)}function ea(e){let t=new Float64Array(100),n=new Float64Array(100),r=new Float64Array(100);for(let i=0;i<e.length;i+=3){let a=Math.min(99,Math.max(0,Math.floor(e[i+1]*100)));t[a]+=e[i],n[a]+=e[i+2],r[a]++}let i=new Float64Array(200),a=0,o=0;for(let e=0;e<100;e++)r[e]&&(a=t[e]/r[e],o=n[e]/r[e]),i[e*2]=a,i[e*2+1]=o;let s=new Float64Array(200);for(let e=0;e<100;e++){let t=0,n=0,r=0;for(let a=-3;a<=3;a++){let o=Math.min(99,Math.max(0,e+a)),s=Math.exp(-(a*a)/6);t+=i[o*2]*s,n+=i[o*2+1]*s,r+=s}s[e*2]=t/r,s[e*2+1]=n/r}return s}var ta={y0:.46,y1:.82,amount:.095};function na(e,t){for(let n=0;n<e.length;n+=3){let r=e[n+1];if(r<=ta.y0)continue;let i=Math.min(1,(r-ta.y0)/(ta.y1-ta.y0)),a=i*i*(3-i*2)*ta.amount,o=Math.min(99,r*100)-.5,s=Math.max(0,Math.min(98,Math.floor(o))),c=Math.max(0,Math.min(1,o-s)),l=t[s*2]*(1-c)+t[s*2+2]*c,u=t[s*2+1]*(1-c)+t[s*2+3]*c,d=e[n]-l,f=e[n+2]-u,p=Math.hypot(d,f)||1,m=d/p,h=f/p,g=Math.max(0,-h),_=Math.max(0,-m),v=Math.max(0,h),y=1+a*(.62+g*.55*g+_*.35-v*.2);e[n]=l+d*y,e[n+2]=u+f*y}return e}var ra=[{y:.105,z:.054,radius:.028,amount:.006,dir:[-.62,-.78]},{y:.076,z:.086,radius:.026,amount:.0015,dir:[-.88,-.47]}];function ia(e,t){for(let n=0;n<e.length;n+=3){let r=e[n+1],i=e[n+2];for(let a of t){let t=(r-a.y)/a.radius,o=(i-a.z)/a.radius,s=t*t+o*o;if(s<9){let t=a.amount*Math.exp(-s);e[n+1]+=a.dir[0]*t,e[n+2]+=a.dir[1]*t}}}}function aa(e){return ia(e,ra),e}var oa={center:[.004,.028,-.022],grow:[.045,.11],reach:.035,fade:[-.02,.035],sole:.012,lift:.003,rim:.034,round:[{y:.055,z:-.053,radius:.014,amount:.0012,dir:[-.34,.94]},{y:.009,z:-.048,radius:.014,amount:.0012,dir:[-.45,-.89]}]};function sa(e){let[t,n,r]=oa.center;for(let i=0;i<e.length;i+=3){let a=e[i+1],o=e[i+2];if(o>=oa.fade[1]||a>n+oa.reach*3)continue;let s=Math.min(1,Math.max(0,(o-oa.fade[0])/(oa.fade[1]-oa.fade[0]))),c=1-s*s*(3-s*2),l=e[i]-t,u=o-r,d=c*Math.exp(-(((a-n)/oa.reach)**2)),f=Math.min(1.5,(l*l+u*u)/(oa.rim*oa.rim));e[i]+=l*d*oa.grow[0],e[i+1]+=oa.lift*f*c*Math.exp(-((a/oa.sole)**2)),e[i+2]+=Math.min(u,0)*d*oa.grow[1]}return ia(e,oa.round),e}var ca=[{c:[-.003,.497,.08],r:[.024,.027,.03],a:.0024,d:[0,0,1],flat:1.6},{c:[-.003,.462,.07],r:[.03,.008,.03],a:-.0012,d:[0,0,1]},{c:[-.002,.438,.066],r:[.012,.016,.03],a:.001,d:[0,0,1]},{c:[-.041,.498,.06],r:[.012,.024,.02],a:-.0016,d:[-.64,0,.77]},{c:[.033,.498,.056],r:[.012,.024,.02],a:-.0014,d:[.64,0,.77]},{c:[.001,.497,-.047],r:[.02,.034,.03],a:-.0024,d:[0,0,-1]},{c:[-.04,.525,-.018],r:[.009,.05,.02],a:.0021,d:[-.64,0,-.77]},{c:[.034,.525,-.022],r:[.009,.05,.02],a:.0019,d:[.64,0,-.77]},{c:[-.029,.086,.008],r:[.015,.017,.016],a:.0026,d:[-1,0,0]},{c:[.045,.073,-.002],r:[.013,.015,.014],a:.0012,d:[1,0,0]},{c:[.01,.115,-.042],r:[.0075,.065,.03],a:.0022,d:[0,0,-1]},{c:[.032,.085,-.028],r:[.01,.03,.012],a:-.0024,d:[.7,0,-.7]},{c:[-.014,.09,-.026],r:[.01,.03,.012],a:-.0024,d:[-.7,0,-.7]},{c:[.006,.3,.044],r:[.009,.12,.03],a:8e-4,d:[0,0,1]}],la=[{c:[-.003,.49,.075],r:[.04,.046,.04],a:1,d:[0,0,1]},{c:[.006,.028,-.04],r:[.036,.034,.03],a:.8,d:[0,-.3,-.95]},{c:[-.005,.012,.185],r:[.055,.022,.035],a:.75,d:[0,.2,.98]},{c:[-.031,.086,.008],r:[.016,.017,.016],a:.5,d:[-1,0,0]},{c:[.046,.073,-.002],r:[.016,.017,.016],a:.5,d:[1,0,0]}];function ua(e,t,n,r,i,a,o){let s=0;for(let c of e){let e=(n-c.c[1])/c.r[1];if(e>2.6||e<-2.6)continue;let l=(t-c.c[0])/c.r[0],u=(r-c.c[2])/c.r[2],d=l*l+e*e+u*u;if(d>7)continue;let f=Math.min(1,Math.max(0,(i*c.d[0]+a*c.d[1]+o*c.d[2])/.5));s+=c.a*Math.exp(-(d**+(c.flat||1)))*f*f*(3-f*2)}return s}function da(e,t,n,r,i,a){return Math.min(1,ua(la,e,t,n,r,i,a))}function fa(e,t,n){let r=Xi(e,t,n),i=e.length/3,a=new Float32Array(i),o=new Float32Array(i),s=new Float32Array(i*2);for(let t=0;t<i;t++)if(n[t]===t){let n=e[t*3],i=e[t*3+1],s=e[t*3+2],c=r[t*3],l=r[t*3+1],u=r[t*3+2];a[t]=ua(ca,n,i,s,c,l,u),o[t]=da(n,i,s,c,l,u)}for(let t=0;t<i;t++){let i=n[t],c=a[i];s[t*2]=Math.max(-1,Math.min(1,-c/.0022)),s[t*2+1]=o[i],c&&(e[t*3]+=r[t*3]*c,e[t*3+1]+=r[t*3+1]*c,e[t*3+2]+=r[t*3+2]*c)}return s}function pa({values:e,stride:t,quads:n}){let r=e.length/t,i=n.length/4,a=new Float32Array(i*t);for(let r=0;r<i;r++)for(let i=0;i<4;i++){let o=n[r*4+i];for(let n=0;n<t;n++)a[r*t+n]+=e[o*t+n]/4}let o=new Map,s=new Uint32Array(i*4),c=[],l=[],u=[];for(let e=0;e<i;e++)for(let i=0;i<4;i++){let d=n[e*4+i],f=n[e*4+(i+1)%4],p=d<f?d*r+f:f*r+d,m=o.get(p);if(m===void 0){m=c.length/2,o.set(p,m),c.push(d,f),u.push(0);for(let e=0;e<t;e++)l.push(0)}s[e*4+i]=m,u[m]++;for(let n=0;n<t;n++)l[m*t+n]+=a[e*t+n]}let d=c.length/2,f=new Float32Array((r+d+i)*t);f.set(a,(r+d)*t);let p=new Float32Array(r*t),m=new Float32Array(r*t),h=new Float32Array(r*t),g=new Uint16Array(r),_=new Uint16Array(r),v=new Uint16Array(r);for(let n=0;n<d;n++){let i=c[n*2],a=c[n*2+1],o=u[n]===1;g[i]++,g[a]++,o&&(_[i]++,_[a]++);for(let s=0;s<t;s++){let c=(e[i*t+s]+e[a*t+s])/2;p[i*t+s]+=c,p[a*t+s]+=c,o&&(m[i*t+s]+=c,m[a*t+s]+=c),f[(r+n)*t+s]=o?c:(c*2+l[n*t+s])/4}}for(let e=0;e<i;e++)for(let r=0;r<4;r++){let i=n[e*4+r];v[i]++;for(let n=0;n<t;n++)h[i*t+n]+=a[e*t+n]}for(let n=0;n<r;n++){let r=v[n];for(let i=0;i<t;i++){let a=n*t+i;f[a]=_[n]?.5*e[a]+.5*m[a]/_[n]:r?(h[a]/r+2*p[a]/g[n]+(r-3)*e[a])/r:e[a]}}let y=new Uint32Array(i*16);for(let e=0;e<i;e++)for(let t=0;t<4;t++)y.set([n[e*4+t],r+s[e*4+t],r+d+e,r+s[e*4+(t+3)%4]],(e*4+t)*4);return{values:f,stride:t,quads:y}}var ma=new Float64Array(6);function ha(e,t,n,r,i,a,o,s,c,l,u,d,f){let p=o-r,m=s-i,h=c-a,g=l-r,_=u-i,v=d-a,y=e-r,b=t-i,x=n-a,S=p*y+m*b+h*x,C=g*y+_*b+v*x,w=(e,t,n)=>{f[0]=e,f[1]=t,f[2]=n,f[3]=e*r+t*o+n*l,f[4]=e*i+t*s+n*u,f[5]=e*a+t*c+n*d};if(S<=0&&C<=0)return w(1,0,0);let T=e-o,E=t-s,D=n-c,O=p*T+m*E+h*D,k=g*T+_*E+v*D;if(O>=0&&k<=O)return w(0,1,0);let A=S*k-O*C;if(A<=0&&S>=0&&O<=0){let e=S/(S-O);return w(1-e,e,0)}let j=e-l,M=t-u,ee=n-d,te=p*j+m*M+h*ee,ne=g*j+_*M+v*ee;if(ne>=0&&te<=ne)return w(0,0,1);let N=te*C-S*ne;if(N<=0&&C>=0&&ne<=0){let e=C/(C-ne);return w(1-e,0,e)}let P=O*ne-te*k;if(P<=0&&k-O>=0&&te-ne>=0){let e=(k-O)/(k-O+(te-ne));return w(0,1-e,e)}let F=1/(P+N+A),I=N*F,re=A*F;return w(1-I-re,I,re)}var ga=class{constructor({pos:e,nrm:t,uv:n,idx:r,ry:i=null,height:a=null,legTris:o=1/0,islandOf:s=null},c=.012){this.pos=e,this.nrm=t,this.uv=n,this.idx=r,this.ry=i,this.height=a,this.legTris=o,this.cell=c;let l=this.triCount=r.length/3;this.triC=new Float32Array(l*4),this.triUV=new Float32Array(l*4);for(let e=0;e<l;e++){let t=r[e*3]*2,i=r[e*3+1]*2,a=r[e*3+2]*2,o=e*4;this.triUV[o]=Math.min(n[t],n[i],n[a]),this.triUV[o+1]=Math.min(n[t+1],n[i+1],n[a+1]),this.triUV[o+2]=Math.max(n[t],n[i],n[a]),this.triUV[o+3]=Math.max(n[t+1],n[i+1],n[a+1])}let u=new Int32Array(e.length/3);for(let e=0;e<u.length;e++)u[e]=e;let d=e=>{for(;u[e]!==e;)u[e]=u[u[e]],e=u[e];return e};for(let e=0;e<l;e++){let t=d(r[e*3]),n=d(r[e*3+1]),i=d(r[e*3+2]);u[n]=t,u[d(i)]=t}let f=new Map;this.triIsland=new Int32Array(l);for(let e=0;e<l;e++){if(s&&s[e]>=0)continue;let t=d(r[e*3]);f.has(t)||f.set(t,f.size),this.triIsland[e]=f.get(t)}if(s)for(let e=0;e<l;e++)s[e]>=0&&(this.triIsland[e]=this.triIsland[s[e]]);this.islandCount=f.size,this.mark=new Int32Array(l),this.skip=new Uint8Array(l),this.query=0,this.min=[0,0,0],this.max=[0,0,0],this.dims=[1,1,1],this.cellStart=new Int32Array(2),this.cellTris=new Int32Array,this.hit={x:0,y:0,z:0,nx:0,ny:1,nz:0,u:0,v:0,tri:-1,dist:1/0,side:1,leg:0,ry:0,height:0,t:0},this.rebuild()}rebuild(e=this.triCount){let t=this.pos,n=this.idx,r=this.triC,i=this.skip,a=this.cell;this.active=e;let o=1/0,s=1/0,c=1/0,l=-1/0,u=-1/0,d=-1/0;for(let a=0;a<e;a++){if(i[a])continue;let e=n[a*3]*3,f=n[a*3+1]*3,p=n[a*3+2]*3,m=(t[e]+t[f]+t[p])/3,h=(t[e+1]+t[f+1]+t[p+1])/3,g=(t[e+2]+t[f+2]+t[p+2])/3,_=Math.sqrt(Math.max((t[e]-m)**2+(t[e+1]-h)**2+(t[e+2]-g)**2,(t[f]-m)**2+(t[f+1]-h)**2+(t[f+2]-g)**2,(t[p]-m)**2+(t[p+1]-h)**2+(t[p+2]-g)**2)),v=a*4;r[v]=m,r[v+1]=h,r[v+2]=g,r[v+3]=_,m-_<o&&(o=m-_),m+_>l&&(l=m+_),h-_<s&&(s=h-_),h+_>u&&(u=h+_),g-_<c&&(c=g-_),g+_>d&&(d=g+_)}let f=.03;this.min[0]=o-f,this.min[1]=s-f,this.min[2]=c-f,this.max[0]=l+f,this.max[1]=u+f,this.max[2]=d+f;for(let e=0;e<3;e++)this.dims[e]=Math.max(1,Math.ceil((this.max[e]-this.min[e])/a));let p=this.dims[0],m=this.dims[1],h=this.dims[2],g=p*m*h,_=this.min[0],v=this.min[1],y=this.min[2],b=1/a,x=(e,t,n)=>{let r=Math.floor((e-t)*b);return r<0?0:r>=n?n-1:r},S=g+1===this.cellStart.length?this.cellStart.fill(0):new Int32Array(g+1),C=this._range&&this._range.length>=e*6?this._range:this._range=new Int32Array(this.triCount*6),w=0;for(let r=0;r<e;r++){if(i[r])continue;let e=n[r*3]*3,a=n[r*3+1]*3,o=n[r*3+2]*3,s=r*6,c=x(Math.min(t[e],t[a],t[o])-.002,_,p),l=x(Math.max(t[e],t[a],t[o])+.002,_,p),u=x(Math.min(t[e+1],t[a+1],t[o+1])-.002,v,m),d=x(Math.max(t[e+1],t[a+1],t[o+1])+.002,v,m),f=x(Math.min(t[e+2],t[a+2],t[o+2])-.002,y,h),g=x(Math.max(t[e+2],t[a+2],t[o+2])+.002,y,h);C[s]=c,C[s+1]=l,C[s+2]=u,C[s+3]=d,C[s+4]=f,C[s+5]=g;for(let e=f;e<=g;e++)for(let t=u;t<=d;t++)for(let n=c;n<=l;n++)S[n+p*(t+m*e)+1]++;w+=(l-c+1)*(d-u+1)*(g-f+1)}for(let e=0;e<g;e++)S[e+1]+=S[e];this.cellStart=S,this.cellTris.length<w&&(this.cellTris=new Int32Array(Math.ceil(w*1.2)));let T=this._fill2&&this._fill2.length>=g?this._fill2:this._fill2=new Int32Array(g);T.set(S.subarray(0,g));let E=this.cellTris;for(let t=0;t<e;t++){if(i[t])continue;let e=t*6;for(let n=C[e+4];n<=C[e+5];n++)for(let r=C[e+2];r<=C[e+3];r++)for(let i=C[e];i<=C[e+1];i++)E[T[i+p*(r+m*n)]++]=t}}_cx(e){let t=Math.floor((e-this.min[0])/this.cell),n=this.dims[0];return t<0?0:t>=n?n-1:t}_cy(e){let t=Math.floor((e-this.min[1])/this.cell),n=this.dims[1];return t<0?0:t>=n?n-1:t}_cz(e){let t=Math.floor((e-this.min[2])/this.cell),n=this.dims[2];return t<0?0:t>=n?n-1:t}inBounds(e,t,n,r=0){return e>this.min[0]-r&&e<this.max[0]+r&&t>this.min[1]-r&&t<this.max[1]+r&&n>this.min[2]-r&&n<this.max[2]+r}closest(e,t,n,r=.02){if(!this.inBounds(e,t,n,r))return null;let i=++this.query,a=this.dims[0],o=this.dims[1],s=this._cx(e-r),c=this._cx(e+r),l=this._cy(t-r),u=this._cy(t+r),d=this._cz(n-r),f=this._cz(n+r),p=r*r,m=-1,h=0,g=0,_=0,v=this.pos,y=this.idx;for(let r=d;r<=f;r++)for(let d=l;d<=u;d++)for(let l=s;l<=c;l++){let s=l+a*(d+o*r);for(let r=this.cellStart[s],a=this.cellStart[s+1];r<a;r++){let a=this.cellTris[r];if(this.mark[a]===i)continue;this.mark[a]=i;let o=a*4,s=e-this.triC[o],c=t-this.triC[o+1],l=n-this.triC[o+2],u=this.triC[o+3],d=Math.sqrt(p)+u;if(s*s+c*c+l*l>d*d)continue;let f=y[a*3]*3,b=y[a*3+1]*3,x=y[a*3+2]*3;ha(e,t,n,v[f],v[f+1],v[f+2],v[b],v[b+1],v[b+2],v[x],v[x+1],v[x+2],ma);let S=ma[3],C=ma[4],w=ma[5],T=(e-S)**2+(t-C)**2+(n-w)**2;T<p&&(p=T,m=a,h=ma[0],g=ma[1],_=ma[2])}}return m<0?null:this._fill(m,h,g,_,e,t,n)}_fill(e,t,n,r,i,a,o){let s=this.pos,c=this.nrm,l=this.uv,u=this.idx,d=u[e*3],f=u[e*3+1],p=u[e*3+2],m=this.hit;m.x=t*s[d*3]+n*s[f*3]+r*s[p*3],m.y=t*s[d*3+1]+n*s[f*3+1]+r*s[p*3+1],m.z=t*s[d*3+2]+n*s[f*3+2]+r*s[p*3+2];let h=t*c[d*3]+n*c[f*3]+r*c[p*3],g=t*c[d*3+1]+n*c[f*3+1]+r*c[p*3+1],_=t*c[d*3+2]+n*c[f*3+2]+r*c[p*3+2],v=Math.hypot(h,g,_)||1;m.nx=h/v,m.ny=g/v,m.nz=_/v,m.u=t*l[d*2]+n*l[f*2]+r*l[p*2],m.v=t*l[d*2+1]+n*l[f*2+1]+r*l[p*2+1],m.tri=e,m.leg=e<this.legTris?0:1,m.ry=this.ry?t*this.ry[d]+n*this.ry[f]+r*this.ry[p]:m.y,m.height=this.height?t*this.height[d]+n*this.height[f]+r*this.height[p]:m.y;let y=i-m.x,b=a-m.y,x=o-m.z;return m.dist=Math.hypot(y,b,x),m.side=y*m.nx+b*m.ny+x*m.nz>=0?1:-1,m}raycast(e,t,n,r,i,a,o=10,s=-1){let c=0,l=o,u=[e,t,n],d=[r,i,a];for(let e=0;e<3;e++){if(Math.abs(d[e])<1e-9){if(u[e]<this.min[e]||u[e]>this.max[e])return null;continue}let t=(this.min[e]-u[e])/d[e],n=(this.max[e]-u[e])/d[e];if(t>n&&([t,n]=[n,t]),c=Math.max(c,t),l=Math.min(l,n),c>l)return null}let f=++this.query,p=this.cell*.45,m=this.pos,h=this.idx,g=this.legTris,_=1/0,v=-1,y=0,b=0,x=-1;for(let u=c;u<=l+p&&!(u>_+this.cell);u+=p){let c=this._cx(e+r*u)+this.dims[0]*(this._cy(t+i*u)+this.dims[1]*this._cz(n+a*u));if(c!==x){x=c;for(let l=this.cellStart[c],u=this.cellStart[c+1];l<u;l++){let c=this.cellTris[l];if(this.mark[c]===f||(this.mark[c]=f,s>=0&&(c<g?0:1)===s))continue;let u=h[c*3]*3,d=h[c*3+1]*3,p=h[c*3+2]*3,x=m[d]-m[u],S=m[d+1]-m[u+1],C=m[d+2]-m[u+2],w=m[p]-m[u],T=m[p+1]-m[u+1],E=m[p+2]-m[u+2],D=i*E-a*T,O=a*w-r*E,k=r*T-i*w,A=x*D+S*O+C*k;if(Math.abs(A)<1e-12)continue;let j=1/A,M=e-m[u],ee=t-m[u+1],te=n-m[u+2],ne=(M*D+ee*O+te*k)*j;if(ne<0||ne>1)continue;let N=ee*C-te*S,P=te*x-M*C,F=M*S-ee*x,I=(r*N+i*P+a*F)*j;if(I<0||ne+I>1)continue;let re=(w*N+T*P+E*F)*j;re>1e-5&&re<=o&&re<_&&(_=re,v=c,y=ne,b=I)}}}if(v<0)return null;let S=this._fill(v,1-y-b,y,b,e+r*_,t+i*_,n+a*_);return S.t=_,S}uvRects(e,t,n,r,i){if(i.length=0,!this.inBounds(e,t,n,r))return i;let a=++this.query,o=new Map,s=this._cx(e-r),c=this._cx(e+r),l=this._cy(t-r),u=this._cy(t+r),d=this._cz(n-r),f=this._cz(n+r);for(let i=d;i<=f;i++)for(let d=l;d<=u;d++)for(let l=s;l<=c;l++){let s=l+this.dims[0]*(d+this.dims[1]*i);for(let i=this.cellStart[s],c=this.cellStart[s+1];i<c;i++){let s=this.cellTris[i];if(this.mark[s]===a)continue;this.mark[s]=a;let c=s*4;if(Math.hypot(e-this.triC[c],t-this.triC[c+1],n-this.triC[c+2])>r+this.triC[c+3])continue;let l=this.triIsland[s],u=o.get(l);u||(u=[1/0,1/0,-1/0,-1/0],o.set(l,u)),u[0]=Math.min(u[0],this.triUV[c]),u[1]=Math.min(u[1],this.triUV[c+1]),u[2]=Math.max(u[2],this.triUV[c+2]),u[3]=Math.max(u[3],this.triUV[c+3])}}for(let e of o.values())i.push(e);return i}},_a=[.13,.09];function va(e){let t=e.attributes.position.array,n=e.attributes.normal.array,r=n.length/3,i=new Float32Array(r*3);for(let e=0;e<r;e++){let r=n[e*3],a=n[e*3+1],o=n[e*3+2],s=Math.min(t[e*3+1]-_a[0],0),c=Math.min(t[e*3+2]-_a[1],0),l=Math.hypot(s,c),u=s<0?-c/l:1,d=s<0?-s/l:0,f=u*a+d*o,p=-f*r,m=u-f*a,h=d-f*o,g=Math.hypot(p,m,h);g<1e-4&&(p=-(d*a-u*o)*r,m=d-(d*a-u*o)*a,h=-u-(d*a-u*o)*o,g=Math.hypot(p,m,h)||1),i[e*3]=p/g,i[e*3+1]=m/g,i[e*3+2]=h/g}e.setAttribute(`legTangent`,new N(i,3))}var ya=.01,ba=.34;function xa(e,t){return e[Math.min(e.length-1,Math.max(0,Math.floor(t/ya)))]/ba}function Sa(e,t=.105,n=ba){let r=e.attributes.position.array,i=r.length/3,a=ya,o=Math.ceil(1/a),s=new Float64Array(o),c=new Float64Array(o),l=new Float64Array(o);for(let e=0;e<i;e++){let n=r[e*3+1];if(n<t)continue;let i=Math.min(99,Math.floor(n/a));s[i]+=r[e*3],c[i]+=r[e*3+2],l[i]++}let u=new Float64Array(o),d=new Float64Array(o);for(let e=0;e<i;e++){let n=r[e*3+1];if(n<t)continue;let i=Math.min(99,Math.floor(n/a)),o=s[i]/l[i],f=c[i]/l[i];u[i]+=Math.hypot(r[e*3]-o,r[e*3+2]-f),d[i]++}let f=new Float64Array(o),p=0;for(let e=0;e<o;e++)d[e]>0&&(p=u[e]/d[e]*Math.PI*2),f[e]=p;let m=f.findIndex(e=>e>0);for(let e=0;e<m;e++)f[e]=f[m];let h=new Float64Array(o);for(let e=0;e<o;e++){let t=0,n=0;for(let r=-4;r<=4;r++){let i=Math.min(99,Math.max(0,e+r)),a=Math.exp(-(r*r)/8);t+=f[i]*a,n+=a}h[e]=t/n}let g=new Float32Array(i);for(let e=0;e<i;e++){let t=Math.min(99,Math.max(0,Math.floor(r[e*3+1]/a)));g[e]=h[t]/n}return e.setAttribute(`stretch`,new N(g,1)),h}var Ca=2,wa=1,Ta={cut:.112,to:.13,maxY:.09};function Ea(e){let t=e.attributes.position.array,n=e.index.array,r=[];for(let e=0;e<n.length;e+=3){let i=[n[e],n[e+1],n[e+2]];i.some(e=>t[e*3+2]>Ta.cut-.001)&&i.every(e=>t[e*3+1]<Ta.maxY)&&r.push(...i)}let i=new k;for(let t of Object.keys(e.attributes))i.setAttribute(t,e.attributes[t]);return i.setIndex(new N(new Uint32Array(r),1)),i.boundingSphere=e.boundingSphere,i.boundingBox=e.boundingBox,i}var Da=.004,Oa=3,ka=(e,t)=>e[0]*t[0]+e[1]*t[1]+e[2]*t[2],Aa=(e,t,n)=>{let r=Math.min(1,Math.max(0,(n-e)/(t-e)));return r*r*(3-2*r)};function ja(e){let t=[];for(let n=0;n<e.idx.length;n+=3){let r=[e.idx[n],e.idx[n+1],e.idx[n+2]];r.every(t=>e.pos[t*3+1]<Ta.maxY+.02)&&r.some(t=>e.pos[t*3+2]>Ta.cut-.03)&&r.some(t=>e.pos[t*3+2]<Ta.to+.01)&&t.push(...r)}return new ga({...e,idx:new Uint32Array(t)},.004)}function Ma(e,t,n,r,i){for(let a=i/8;a<i;a*=2){let i=e.closest(t,n,r,a);if(i)return i}return e.closest(t,n,r,i)}function Na(e,t,n,r,i){let a=e.positions.length/3,o=new Float32Array(a*4);for(let t=0;t<a;t++)o.set([e.positions[t*3],e.positions[t*3+1],e.positions[t*3+2],e.shade[t]/255],t*4);let s=e.indices.length/6,c=new Uint32Array(s*4);for(let t=0;t<s;t++)c.set([e.indices[t*6],e.indices[t*6+1],e.indices[t*6+2],e.indices[t*6+5]],t*4);let l={values:o,stride:4,quads:c};for(let e=0;e<r;e++)l=pa(l);let u=l.values.length/4,d=new Float32Array(u*3),f=new Float32Array(u*2).fill(-1),p=new Float32Array(u),m=new Float32Array(u),h=new Float32Array(u*3),g=new Int32Array(u).fill(-1),_=new Float32Array(u),v=new ga(n),y=ja(t);for(let e=0;e<u;e++){let t=l.values[e*4],n=l.values[e*4+1],r=l.values[e*4+2];p[e]=l.values[e*4+3];let i=Ma(v,t,n,r,.03);i&&(f[e*2]=i.u,f[e*2+1]=i.v,g[e]=i.tri,_[e]=i.dist);let a=1-Aa(Ta.cut+.001,Ta.to,r),o=a>0?Ma(y,t,n,r,.01):null;o&&(m[e]=a,h.set([o.nx,o.ny,o.nz],e*3),t+=(o.x-t)*a,n+=(o.y-n)*a,r+=(o.z-r)*a),d.set([t,n,r],e*3)}let b=[];for(let e=0;e<l.quads.length/4;e++){let[t,n,r,a]=l.quads.subarray(e*4,e*4+4);[t,n,r,a].some(e=>d[e*3+2]>Ta.cut-i)&&b.push(t,n,r,t,r,a)}let x=new Uint32Array(b),{sources:S,seamUvs:C,uvTri:w}=Pa(d,f,x,n,v.triIsland,{tris:g,dists:_}),T=S.length;if(!T)return{positions:d,uvs:f,shade:p,onStocking:m,stockingNormals:h,triangles:x,uvTri:w};let E=(e,t)=>{let n=new Float32Array((u+T)*t);return n.set(e),S.forEach((r,i)=>n.set(e.subarray(r*t,(r+1)*t),(u+i)*t)),n},D=E(f,2);return D.set(C,u*2),{positions:E(d,3),uvs:D,shade:E(p,1),onStocking:E(m,1),stockingNormals:E(h,3),triangles:x,uvTri:w}}function Pa(e,t,n,r,i,a){let o=e.length/3,s=r.idx.length/3,c=[],l=[],u=new Int32Array(n.length/3),d=new Map,f=new Float32Array(s).fill(-1),p=e=>{if(f[e]<0)for(let t=0;t<3;t++){let n=r.idx[e*3+t],i=r.idx[e*3+(t+1)%3],a=Math.hypot(r.pos[n*3]-r.pos[i*3],r.pos[n*3+1]-r.pos[i*3+1],r.pos[n*3+2]-r.pos[i*3+2]),o=Math.max(Math.abs(r.uv[n*2]-r.uv[i*2]),Math.abs(r.uv[n*2+1]-r.uv[i*2+1]));f[e]=Math.max(f[e],a>0?o/a:0)}return f[e]},m=(n,r)=>{if(i[a.tris[n]]!==i[a.tris[r]])return!0;let o=Oa*Math.max(p(a.tris[n]),p(a.tris[r]))*Math.hypot(e[n*3]-e[r*3],e[n*3+1]-e[r*3+1],e[n*3+2]-e[r*3+2]);return Math.abs(t[n*2]-t[r*2])>o||Math.abs(t[n*2+1]-t[r*2+1])>o};for(let t=0;t<n.length;t+=3){let i=[n[t],n[t+1],n[t+2]],f=i.filter(e=>a.tris[e]>=0);if(f.length<3){u[t/3]=f.length?a.tris[f[0]]:-1;continue}let p=i[0];for(let e of i)a.dists[e]<a.dists[p]&&(p=e);let h=u[t/3]=a.tris[p];if(!m(i[0],i[1])&&!m(i[1],i[2])&&!m(i[2],i[0]))continue;let g=i.filter(e=>e!==p),_=g.filter(e=>m(p,e)),v=_.length?_:g,[y,b,x]=[r.idx[h*3],r.idx[h*3+1],r.idx[h*3+2]],S=(e,t)=>[0,1,2].map(n=>r.pos[t*3+n]-r.pos[e*3+n]),C=S(y,b),w=S(y,x),T=ka(C,C),E=ka(C,w),D=ka(w,w),O=T*D-E*E;for(let u=0;u<3;u++){let f=i[u];if(!v.includes(f)||a.tris[f]===h||O<=0)continue;let p=f*s+h,m=d.get(p);if(m===void 0){m=o+c.length,d.set(p,m),c.push(f);let t=[0,1,2].map(t=>e[f*3+t]-r.pos[y*3+t]),n=ka(t,C),i=ka(t,w),a=(D*n-E*i)/O,s=(T*i-E*n)/O,u=1-a-s;l.push(u*r.uv[y*2]+a*r.uv[b*2]+s*r.uv[x*2],u*r.uv[y*2+1]+a*r.uv[b*2+1]+s*r.uv[x*2+1])}n[t+u]=m}}return{sources:c,seamUvs:l,uvTri:u}}var Fa={margin:1e-4,worn:6e-4,edge:.003,broad:.002,local:3e-4,toes:{tight:1e-4,beside:.004,behind:.008,crease:.007},tight:1e-4,loose:15e-5,facing:[.45,.75]};function Ia(e){let t=[];for(let n=0;n<e.idx.length;n+=3){let r=[e.idx[n],e.idx[n+1],e.idx[n+2]];r.every(t=>e.pos[t*3+1]<Ta.maxY+.02)&&r.some(t=>e.pos[t*3+2]>Ta.cut-.01)&&t.push(...r)}return new ga({...e,idx:new Uint32Array(t)},.003)}function La(e,t,n,r,i){let a=e.length/3,o=new Float32Array(a*4),s=Ia(i),{margin:c,tight:l,loose:u,facing:d,toes:f}=Fa,p=Yi(e),m=(t,n)=>{let r=(e,n,r)=>`${Math.floor(e/t)},${Math.floor(n/t)},${Math.floor(r/t)}`,i=new Map;for(let t=0;t<a;t++)if(p[t]===t&&n(t)){let n=r(e[t*3],e[t*3+1],e[t*3+2]),a=i.get(n);a?a.push(t):i.set(n,[t])}return(n,a,o,s)=>{for(let c=0;c<27;c++){let l=i.get(r(n+(c%3-1)*t,a+((c/3|0)%3-1)*t,o+((c/9|0)-1)*t));for(let t of l??[])s(t,(e[t*3]-n)**2+(e[t*3+1]-a)**2+(e[t*3+2]-o)**2)}}},h=[];for(let e=0;e<a;e++)p[e]===e&&n[e]>.2&&h.push(e);let g=new Float32Array(a);for(let n=0;n<a;n++){if(p[n]!==n)continue;let r=1/0;for(let t of h)r=Math.min(r,Math.abs(e[t*3]-e[n*3]));let i=1/0;for(let t of h)Math.abs(e[t*3]-e[n*3])<r+f.beside&&(i=Math.min(i,e[t*3+2]));i-=f.crease*Aa(-.2,.3,-t[n*3+1]),g[n]=i<1/0?Aa(i-f.behind,i,e[n*3+2]):0}let _=new Float32Array(a*3),v=new Float32Array(a);for(let n=0;n<a;n++){if(p[n]!==n)continue;let r=e[n*3],i=e[n*3+1],a=e[n*3+2],o=Ma(s,r,i,a,u);if(!o)continue;let m=-o.side*o.dist,h=t[n*3]*o.nx+t[n*3+1]*o.ny+t[n*3+2]*o.nz,y=1+(f.tight/l-1)*g[n];v[n]=m<=c?+(h>d[0]&&m>-.001):(1-Aa(l*y,u*y,m))*Aa(d[0],d[1],h),_.set([o.x-o.nx*c-r,o.y-o.ny*c-i,o.z-o.nz*c-a],n*3)}let{broad:y,local:b}=Fa,x=y*2,S=m(x,()=>!0),C=new Float32Array(a*3);for(let t=0;t<a;t++){if(p[t]!==t)continue;let n=e[t*3],r=e[t*3+1],i=e[t*3+2],a=0,o=0,s=0,c=0;S(n,r,i,(e,t)=>{if(t<=x*x){let n=Math.exp(-t/(2*y*y));c+=n,a+=n*v[e]*_[e*3],o+=n*v[e]*_[e*3+1],s+=n*v[e]*_[e*3+2]}}),a/=c,o/=c,s/=c;let l=_[t*3]-a,u=_[t*3+1]-o,d=_[t*3+2]-s,f=v[t]*Math.min(1,b/(Math.hypot(l,u,d)||1));C.set([a+l*f,o+u*f,s+d*f],t*3)}let w=new Float32Array(a);for(let n=0;n<a;n++){if(p[n]!==n)continue;let r=C[n*3],i=C[n*3+1],a=C[n*3+2],l=s.closest(e[n*3]+r,e[n*3+1]+i,e[n*3+2]+a,.001);if(l){let e=t[n*3]*l.nx+t[n*3+1]*l.ny+t[n*3+2]*l.nz,o=-l.side*l.dist;o<c&&e>d[0]&&(r-=l.nx*(c-o),i-=l.ny*(c-o),a-=l.nz*(c-o),o=c),w[n]=(1-Aa(1.3*c,Fa.worn,o))*Aa(d[0],d[1],e)}o.set([r,i,a],n*4)}let T=new Float32Array(a*3);for(let t=0;t<a*3;t++)T[t]=e[t]+o[p[t/3|0]*4+t%3];let E=new ga({pos:T,nrm:t,uv:new Float32Array(a*2),idx:r},.003),D=new Float32Array(a),O=new Uint8Array(i.pos.length/3);for(let e=0;e<s.idx.length;e++){let t=s.idx[e];if(O[t])continue;O[t]=1;let n=E.closest(i.pos[t*3],i.pos[t*3+1],i.pos[t*3+2],6e-4);if(!n||i.nrm[t*3]*n.nx+i.nrm[t*3+1]*n.ny+i.nrm[t*3+2]*n.nz<d[0])continue;let a=c*.6-n.side*n.dist;if(a>0)for(let e=0;e<3;e++){let t=p[r[n.tri*3+e]];D[t]=Math.max(D[t],a)}}for(let e=0;e<a;e++)if(D[e]>0)for(let n=0;n<3;n++)o[e*4+n]-=t[e*3+n]*D[e];let{edge:k}=Fa;for(let t=0;t<a;t++)e[t*3+2]<Ta.cut&&(w[t]=1);let A=w.slice();for(let e=0;e<r.length;e+=3){let t=[p[r[e]],p[r[e+1]],p[r[e+2]]],n=Math.min(w[t[0]],w[t[1]],w[t[2]]);for(let e of t)A[e]=Math.min(A[e],n)}let j=m(k,e=>A[e]<1);w=A.slice();for(let t=0;t<a;t++)p[t]===t&&A[t]>0&&j(e[t*3],e[t*3+1],e[t*3+2],(e,n)=>{w[t]=Math.min(w[t],A[e]+Math.sqrt(n)/k)});for(let e=0;e<a;e++)o[e*4+3]=w[e],p[e]!==e&&o.copyWithin(e*4,p[e]*4,p[e]*4+4);return o}function Ra(e,t){for(let n=0;n<t.onStocking.length;n++){let r=[0,1,2].map(r=>e[n*3+r]+(t.stockingNormals[n*3+r]-e[n*3+r])*t.onStocking[n]),i=Math.hypot(r[0],r[1],r[2])||1;e.set([r[0]/i,r[1]/i,r[2]/i],n*3)}}function za(e,t,n,r){let i=Na(e,t,n,Ca,Da),{positions:a}=i,o=a.length/3,s=Zi(a,i.uvs,i.triangles),c=s.attributes.normal.array;Ra(c,i),va(s);let l=new Float32Array(o),u=new Float32Array(o*2);for(let e=0;e<o;e++)l[e]=xa(r,a[e*3+1]),u[e*2+1]=da(a[e*3],a[e*3+1],a[e*3+2],c[e*3],c[e*3+1],c[e*3+2]);return s.setAttribute(`stretch`,new N(l,1)),s.setAttribute(`skinFx`,new N(u,2)),s.setAttribute(`toeShade`,new N(i.shade,1)),s.setAttribute(`under`,new N(La(a,c,i.shade,i.triangles,t),4)),s}function Ba(e,t,n){let r=Na(e,t,n,wa,0),i=Xi(r.positions,r.triangles,Yi(r.positions));Ra(i,r);let a=new Int32Array(r.positions.length/3).fill(-1),o=0,s=r.triangles.map(e=>a[e]<0?a[e]=o++:a[e]),c=new Float32Array(o*3),l=new Float32Array(o*3),u=new Float32Array(o*2);return a.forEach((e,t)=>{e>=0&&(c.set(r.positions.subarray(t*3,t*3+3),e*3),l.set(i.subarray(t*3,t*3+3),e*3),u.set(r.uvs.subarray(t*2,t*2+2),e*2))}),{pos:c,nrm:l,uv:u,idx:s,uvTri:r.uvTri}}function Va(e){let t=new DataView(e);if(t.getUint32(0,!0)!==1179937895||t.getUint32(4,!0)!==2)throw Error(`not a glTF 2.0 binary`);let n=t.getUint32(12,!0),r=JSON.parse(new TextDecoder().decode(new Uint8Array(e,20,n))),i=20+n+8,a={5121:Uint8Array,5122:Int16Array,5123:Uint16Array,5125:Uint32Array,5126:Float32Array},o={SCALAR:1,VEC2:2,VEC3:3,VEC4:4},s=t=>{let n=r.accessors[t],s=r.bufferViews[n.bufferView],c=a[n.componentType];return new c(e,i+(s.byteOffset||0)+(n.byteOffset||0),n.count*o[n.type])},c=e=>{let t=r.meshes.find(t=>t.name===e);if(!t)throw Error(`model has no "${e}" mesh`);return t},l=c(`stocking`),u=l.primitives[0],d=c(`skinTop`).primitives[0],f=l.extras?.wrapOffsets,p=r.meshes.find(e=>e.name===`forefoot`),m=p?.primitives[0];return{stocking:{positions:s(u.attributes.POSITION),uvs:s(u.attributes.TEXCOORD_0),indices:s(u.indices)},skinTop:{positions:s(d.attributes.POSITION),indices:s(d.indices)},wrapData:f?s(f.accessor):null,forefoot:m?{positions:s(m.attributes.POSITION),shade:s(m.attributes._SHADE),indices:s(m.indices),nails:p?.extras?.nails}:null}}var Ha=1e-5;function Ua(e){let t=typeof atob==`function`?atob(e):Buffer.from(e,`base64`).toString(`binary`),n=new Uint8Array(t.length);for(let e=0;e<t.length;e++)n[e]=t.charCodeAt(e);return new Int16Array(n.buffer)}function Wa(e,t){let n=e.length/3,r=new Float32Array(n*2),i=new Float32Array(e);if(!t)return{pos:i,gapNail:r};let a=Math.min(n,t.length/4);for(let e=0;e<a;e++){i[e*3]+=t[e*4]*Ha,i[e*3+1]+=t[e*4+1]*Ha,i[e*3+2]+=t[e*4+2]*Ha;let n=t[e*4+3];r[e*2]=(n>>4)*2*Ha,r[e*2+1]=(n&15)/15}return{pos:i,gapNail:r}}var Ga=[...Array.from({length:10},(e,t)=>-12+t),...Array.from({length:13},(e,t)=>-2.5+t*.5),...Array.from({length:15},(e,t)=>4+t),...Array.from({length:4},(e,t)=>20+t*2)].map(e=>e/1e3),Ka=[...new Set(Object.values(Se).filter(e=>!e.bare).map(e=>e.cuffY))];async function qa(e,t){let n=await fetch(e);return Ja(e.endsWith(`.glb`)?Va(await n.arrayBuffer()):await n.json(),t)}function Ja(e,{levels:t=2,cuffHeights:n=Ka}={}){let r=e.wrapData||(e.wrap?Ua(e.wrap):null),i={pos:new Float32Array(e.stocking.positions),uv:new Float32Array(e.stocking.uvs),idx:new Uint32Array(e.stocking.indices)},a=ea(i.pos);i=Qi(i.pos,i.uv,i.idx);let o=Wa(i.pos,r),s=Yi(o.pos);na(o.pos,a),aa(o.pos),sa(o.pos);let c=fa(o.pos,i.idx,s),l={pos:o.pos,uv:i.uv,idx:i.idx,nrm:Xi(o.pos,i.idx,s)};for(let e=1;e<t;e++)i=Qi(i.pos,i.uv,i.idx);let u=t>=2?Wa(i.pos,r):o,d=t>=2?Yi(u.pos):s,f=c;t>=2&&(na(u.pos,a),aa(u.pos),sa(u.pos),f=fa(u.pos,i.idx,d));let p=Zi(u.pos,i.uv,i.idx,d);p.setAttribute(`skinFx`,new N(f,2)),p.setAttribute(`toeShade`,new N(new Float32Array(u.pos.length/3),1)),p.setAttribute(`under`,new N(new Float32Array(u.pos.length/3*4),4)),va(p);let m=Sa(p),h=new k;for(let e of Object.keys(p.attributes))h.setAttribute(e,p.attributes[e]);h.setIndex(new N(l.idx,1)),h.boundingSphere=p.boundingSphere,h.boundingBox=p.boundingBox,t>=2&&p.setIndex(new N($i(l.idx,i.idx,u.pos,d,.24),1));let g={pos:u.pos,nrm:p.attributes.normal.array,uv:i.uv,idx:p.index.array},_=e.forefoot?za(e.forefoot,g,l,m):null,v=e.forefoot?Ba(e.forefoot,g,l):null,y=p.attributes,b=n.map(e=>{let t=Ji(y,p.index.array,Ga.map(t=>e+t),[`normal`,`legTangent`]);return y=Object.fromEntries(Object.entries(t.attributes).map(([e,t])=>[e,{array:t,itemSize:y[e].itemSize}])),t.idx}),x=Object.entries(y).map(([e,{array:t,itemSize:n}])=>[e,new N(t,n)]),S=new Map(n.map((e,t)=>{let n=new k;for(let[e,t]of x)n.setAttribute(e,t);return n.setIndex(new N(b[t],1)),n.boundingSphere=p.boundingSphere,n.boundingBox=p.boundingBox,[e,n]})),C=Zi(na(new Float32Array(e.skinTop.positions),a),null,new Uint32Array(e.skinTop.indices));return va(C),C.setAttribute(`stretch`,new N(new Float32Array(C.attributes.position.count).fill(1.5),1)),C.setAttribute(`skinFx`,new N(new Float32Array(C.attributes.position.count*2),2)),C.setAttribute(`toeShade`,new N(new Float32Array(C.attributes.position.count),1)),C.setAttribute(`under`,new N(new Float32Array(C.attributes.position.count*4),4)),C.setAttribute(`uv`,new N(new Float32Array(C.attributes.position.count*2).fill(-1),2)),{stocking:p,stockingAtCuff:S,stockingLow:h,skin:C,circumference:m,collision:l,forefoot:_,forefootCollision:v,nails:e.forefoot?.nails??[]}}var Ya=e=>{let t=Math.cos(e),n=Math.sin(e);return[1,0,0,0,t,-n,0,n,t]},Xa=e=>{let t=Math.cos(e),n=Math.sin(e);return[t,0,n,0,1,0,-n,0,t]},Za=e=>{let t=Math.cos(e),n=Math.sin(e);return[t,-n,0,n,t,0,0,0,1]};function Qa(e,t){let n=Array(9);for(let r=0;r<3;r++)for(let i=0;i<3;i++)n[r*3+i]=e[r*3]*t[i]+e[r*3+1]*t[3+i]+e[r*3+2]*t[6+i];return n}var $a=[`x`,`z`,`yaw`,`roll`,`pitch`,`knee`,`heel`,`ankle`,`toe`];function eo(e,t,n,r={}){for(let i of $a)r[i]=(e[i]||0)+((t[i]||0)-(e[i]||0))*n;return r}function to(e){let t=e[7]-e[5],n=e[2]-e[6],r=e[3]-e[1],i=Math.hypot(t,n,r),a=1/Math.max(i,1e-9);return[t*a,n*a,r*a,Math.atan2(i,e[0]+e[4]+e[8]-1)]}function no(e){let t=(e.yaw||0)*yn,n=(e.roll||0)*yn,r=(e.pitch||0)*yn,i=(e.knee||0)*yn,a=(e.heel||0)*yn,o=Qa(Qa(Xa(t),Za(n)),Ya(r)),s=Qa(o,Ya(i)),c=s[3],l=s[4],u=s[5],d=Math.asin(Math.max(-1,Math.min(1,u))),f=Math.atan2(-c,l),p=d+a+(e.ankle||0)*yn,m=-a+(e.toe||0)*yn,h=Ya(m),g=Qa(Za(f),Ya(p));return{x:e.x||0,z:e.z||0,yaw:t,roll:n,pitch:r,knee:i,ankle:p,ev:f,toe:m,T:h,A:g,K:Ya(i),toeTurn:to(h),ankleTurn:to(g),H:o,on:i||p||f||m?1:0}}var Q={x:0,y:0,z:0,J:new Float64Array(9)},ro=new Float64Array(9),io=new Float64Array(3),ao=new Float64Array(3);function oo(e,t,n){let r=Math.min(1,Math.max(0,(n-e)/(t-e)));return r*r*(3-r*2)}function so(e,t,n){let r=Math.min(1,Math.max(0,(n-e)/(t-e)));return r*6*(1-r)/(t-e)}function co(e,t,n,r,i,a){let o=Q.x-t[0],s=Q.y-t[1],c=Q.z-t[2],l=e[0]*o+e[1]*s+e[2]*c-o,u=e[3]*o+e[4]*s+e[5]*c-s,d=e[6]*o+e[7]*s+e[8]*c-c;if(a){let t=Q.J;for(let a=0;a<3;a++){let o=n*e[a*3]+(a===0?1-n:0),s=n*e[a*3+1]+(a===1?1-n:0),c=n*e[a*3+2]+(a===2?1-n:0),f=a===0?l:a===1?u:d;ro[a*3]=o*t[0]+s*t[3]+c*t[6],ro[a*3+1]=o*t[1]+s*t[4]+c*t[7]+f*r,ro[a*3+2]=o*t[2]+s*t[5]+c*t[8]+f*i}t.set(ro)}Q.x+=n*l,Q.y+=n*u,Q.z+=n*d}function lo(e,t,n,r,i,a,o,s,c){let l=(e*a+t*o+n*s)*(1-r);c[0]=a*r+(t*s-n*o)*i+e*l,c[1]=o*r+(n*a-e*s)*i+t*l,c[2]=s*r+(e*o-t*a)*i+n*l}function uo(e,t,n,r,i,a,o=0,s=0,c=0){let[l,u,d,f]=e,p=Math.cos(f*n),m=Math.sin(f*n),h=Q.x-t[0],g=Q.y-t[1]-o,_=Q.z-t[2];if(lo(l,u,d,p,m,h,g,_,io),a){let e=Q.J,t=(u*io[2]-d*io[1])*f,n=(d*io[0]-l*io[2])*f,a=(l*io[1]-u*io[0])*f;lo(l,u,d,p,m,0,1,0,ao);let o=ao[0],h=ao[1]-1,g=ao[2];for(let f=0;f<3;f++){let _=f===1?r:f===2?i:0,v=f===1?s:f===2?c:0;lo(l,u,d,p,m,e[f],e[3+f],e[6+f],ao),e[f]=ao[0]+t*_-o*v,e[3+f]=ao[1]+n*_-h*v,e[6+f]=ao[2]+a*_-g*v}}Q.x+=io[0]-h,Q.y+=io[1]-g,Q.z+=io[2]-_}function fo(e,t,n,r,i){if(Q.x=t,Q.y=n,Q.z=r,i){let e=Q.J;e[0]=e[4]=e[8]=1,e[1]=e[2]=e[3]=e[5]=e[6]=e[7]=0}if(!e.on)return;let a=W;if(e.toe&&r>a.toeZ[0]&&n<a.toeY[1]){let t=oo(a.toeZ[0],a.toeZ[1],r),o=oo(a.toeY[0],a.toeY[1],n);uo(e.toeTurn,a.toe,t*(1-o),-t*so(a.toeY[0],a.toeY[1],n),so(a.toeZ[0],a.toeZ[1],r)*(1-o),i)}if((e.ankle||e.ev)&&n<a.ankleBackY[1]){let t=1-oo(a.ankleBackZ[0],a.ankleBackZ[1],r),o=so(a.ankleBackZ[0],a.ankleBackZ[1],r),s=a.ankleBackY[0]-a.ankleY[0],c=a.ankleBackY[1]-a.ankleY[1],l=a.ankleY[0]+s*t,u=a.ankleY[1]+c*t,d=Math.min(1,Math.max(0,(n-l)/(u-l))),f=so(l,u,n),p=a.ankleHoldY[0]+(a.ankleHoldY[1]-a.ankleHoldY[0])*t,m=a.ankleHoldEase[0]+(a.ankleHoldEase[1]-a.ankleHoldEase[0])*t,h=Math.min(m,Math.max(0,n-p))/m,g=.5*m*h*h+Math.max(n-p-m,0);uo(e.ankleTurn,a.ankle,1-oo(l,u,n),-f,-f*o*(s+(c-s)*d),i,g,h,o*(h*(a.ankleHoldY[1]-a.ankleHoldY[0])+.5*h*h*(a.ankleHoldEase[1]-a.ankleHoldEase[0])))}e.knee&&n<a.kneeY[1]&&co(e.K,a.knee,1-oo(a.kneeY[0],a.kneeY[1],n),-so(a.kneeY[0],a.kneeY[1],n),0,i)}function po(e,t,n,r=new Float64Array(16)){let i=e.H,a=W.hip,o=t<0?-1:1;for(let e=0;e<3;e++)r[e*4]=o*i[e],r[e*4+1]=i[3+e],r[e*4+2]=i[6+e],r[e*4+3]=0;return r[12]=o*e.x-o*(i[0]*a[0]+i[1]*a[1]+i[2]*a[2]),r[13]=a[1]+n-(i[3]*a[0]+i[4]*a[1]+i[5]*a[2]),r[14]=a[2]+e.z-(i[6]*a[0]+i[7]*a[1]+i[8]*a[2]),r[15]=1,r}function mo(e,t,n,r){let i=n.H,a=W.hip,o=1/0;for(let r=0;r<t.length;r++){let s=t[r]*3;fo(n,e[s],e[s+1],e[s+2],!1);let c=i[3]*(Q.x-a[0])+i[4]*(Q.y-a[1])+i[5]*(Q.z-a[2])+a[1];c<o&&(o=c)}return r-o}function ho(e,t,n,r,i,a,o,s=0){let c=po(n,r,i),l=e.length/3,u=Q.J;for(let r=0;r<l;r++){let i=r*3,l=(s+r)*3;fo(n,e[i],e[i+1],e[i+2],!!o);let d=Q.x,f=Q.y,p=Q.z;if(a[l]=c[0]*d+c[4]*f+c[8]*p+c[12],a[l+1]=c[1]*d+c[5]*f+c[9]*p+c[13],a[l+2]=c[2]*d+c[6]*f+c[10]*p+c[14],!o)continue;let m=t[i],h=t[i+1],g=t[i+2],_=(u[4]*u[8]-u[5]*u[7])*m-(u[3]*u[8]-u[5]*u[6])*h+(u[3]*u[7]-u[4]*u[6])*g,v=-(u[1]*u[8]-u[2]*u[7])*m+(u[0]*u[8]-u[2]*u[6])*h-(u[0]*u[7]-u[1]*u[6])*g,y=(u[1]*u[5]-u[2]*u[4])*m-(u[0]*u[5]-u[2]*u[3])*h+(u[0]*u[4]-u[1]*u[3])*g,b=c[0]*_+c[4]*v+c[8]*y,x=c[1]*_+c[5]*v+c[9]*y,S=c[2]*_+c[6]*v+c[10]*y,C=Math.hypot(b,x,S)||1;o[l]=b/C,o[l+1]=x/C,o[l+2]=S/C}}function go(e,t,n,r,i,a,o=[0,0,0]){let s=po(e,t,n);return fo(e,r,i,a,!1),o[0]=s[0]*Q.x+s[4]*Q.y+s[8]*Q.z+s[12],o[1]=s[1]*Q.x+s[5]*Q.y+s[9]*Q.z+s[13],o[2]=s[2]*Q.x+s[6]*Q.y+s[10]*Q.z+s[14],o}function _o(e,t,n,r){return e.forEach((i,a)=>{if(!i.reach)return;let o=mo(t,n,no(e[1-a]),r),s=0,c=80;if(mo(t,n,no({...i,knee:0}),r)<=o)i.knee=0;else{for(let e=0;e<24;e++){let e=(s+c)/2;mo(t,n,no({...i,knee:e}),r)>o?s=e:c=e}i.knee=(s+c)/2}}),e}var vo=`
float caustics(vec2 p, float t) {
  vec2 q = p;
  q += 0.30 * vec2(sin(q.y * 2.3 + t * 0.9), sin(q.x * 2.1 - t * 0.8));
  q += 0.18 * vec2(sin(q.y * 4.7 - t * 1.3 + 1.7), sin(q.x * 4.3 + t * 1.1 + 0.6));
  float c1 = pow(1.0 - min(abs(sin(q.x * 3.1416) * sin(q.y * 3.1416)) * 2.4, 1.0), 4.0);
  vec2 q2 = vec2(p.x * 0.8 - p.y * 0.6, p.x * 0.6 + p.y * 0.8) * 1.37 + vec2(3.1, 1.7);
  q2 += 0.25 * vec2(sin(q2.y * 2.9 + t * 1.2), sin(q2.x * 2.6 - t * 1.0));
  float c2 = pow(1.0 - min(abs(sin(q2.x * 3.1416) * sin(q2.y * 3.1416)) * 2.4, 1.0), 4.0);
  return c1 * 0.6 + c2 * 0.45 + c1 * c2 * 1.6;
}
`,yo=`
uniform vec3 uTopColor, uBottomColor, uGlowColor;
uniform vec2 uResolution;
vec3 studioGradient(vec2 fragCoord) {
  vec2 st = fragCoord / uResolution;
  vec3 col = mix(uBottomColor, uTopColor, smoothstep(0.0, 1.0, st.y));
  vec2 d = (st - vec2(0.5, 0.58)) * vec2(uResolution.x / uResolution.y, 1.0);
  col += uGlowColor * exp(-dot(d, d) * 3.2);
  return col;
}
#if SCENE > 0
uniform float uBackdropTime;
uniform float uPixelAngle;
uniform float uFocusDist;
uniform float uRain;
uint hashU32(vec2 p) {
  uvec2 bits = floatBitsToUint(p);
  uint h = (bits.x * 0x9E3779B1u) ^ ((bits.y + 0x85EBCA6Bu) * 0xC2B2AE35u);
  h ^= h >> 15;
  h *= 0x2C1B3C6Du;
  h ^= h >> 12;
  h *= 0x297A2D39u;
  h ^= h >> 15;
  return h;
}
float hash21(vec2 p) {
  return float(hashU32(p) >> 8) * (1.0 / 16777216.0);
}
vec2 hash22(vec2 p) {
  uint h = hashU32(p);
  return vec2(float(h >> 8), float((h * 0x9E3779B1u) >> 8)) * (1.0 / 16777216.0);
}
float valueNoise(vec2 p) {
  vec2 i = floor(p), f = fract(p);
  f = f * f * (3.0 - 2.0 * f);
  return mix(mix(hash21(i), hash21(i + vec2(1.0, 0.0)), f.x), mix(hash21(i + vec2(0.0, 1.0)), hash21(i + vec2(1.0, 1.0)), f.x), f.y);
}
float fbm(vec2 p) {
  float amp = 0.5, sum = 0.0;
  for (int i = 0; i < 4; i++) {
    sum += amp * valueNoise(p);
    p = vec2(p.x * 1.6 - p.y * 1.2, p.x * 1.2 + p.y * 1.6) + 7.3;
    amp *= 0.5;
  }
  return sum;
}
float lineIntegral(float x, float period, float halfWidth) {
  float cell = floor(x / period), r = x - cell * period;
  return cell * 2.0 * halfWidth + min(r, halfWidth) + max(r - (period - halfWidth), 0.0);
}
float filteredLines(float x, float period, float halfWidth, float fw) {
  return (lineIntegral(x + 0.5 * fw, period, halfWidth) - lineIntegral(x - 0.5 * fw, period, halfWidth)) / fw;
}
float filteredGrid(vec2 p, float period, float halfWidth, float fw) {
  float lx = filteredLines(p.x, period, halfWidth, fw), ly = filteredLines(p.y, period, halfWidth, fw);
  return lx + ly - lx * ly;
}
float filteredBand(float x, float lo, float hi, float fw) {
  return clamp((min(x + 0.5 * fw, hi) - max(x - 0.5 * fw, lo)) / fw, 0.0, 1.0);
}
float footprint(float t, float cosTheta, float defocus) {
  return t * uPixelAngle / max(cosTheta, 0.07) + defocus * abs(t - uFocusDist) + 1e-5;
}
float sdRoundBox(vec2 p, vec2 center, vec2 halfSize, float radius) {
  vec2 q = abs(p - center) - halfSize + radius;
  return length(max(q, 0.0)) + min(max(q.x, q.y), 0.0) - radius;
}
float sdEllipse(vec2 p, vec2 center, vec2 radii) {
  return (length((p - center) / radii) - 1.0) * min(radii.x, radii.y);
}
${vo}bool onFloorDisk(vec3 p) {
  return dot(p.xz, p.xz) < 1.59 * 1.59;
}
bool hitFloorDisk = false;
bool intersectBox(vec3 ro, vec3 rd, vec3 boxMin, vec3 boxMax, out float t, out vec3 n) {
  vec3 t0 = (boxMin - ro) / rd, t1 = (boxMax - ro) / rd;
  vec3 tNear = min(t0, t1), tFar = max(t0, t1);
  t = max(tNear.x, max(tNear.y, tNear.z));
  n = -sign(rd) * step(tNear.yzx, tNear.xyz) * step(tNear.zxy, tNear.xyz);
  return t < min(tFar.x, min(tFar.y, tFar.z)) && t > 0.0;
}
#endif
#if SCENE == 1
const vec3 ROOM_MIN = vec3(-1.45, 0.0, -1.30), ROOM_MAX = vec3(2.3, 2.5, 2.9);
const vec3 TUB_MIN = vec3(-1.45, 0.0, -1.30), TUB_MAX = vec3(0.62, 0.56, -0.56);
const float DEFOCUS = 0.011;
vec3 wallColor(vec3 p, vec3 n, float fw, bool detail) {
  vec2 st = vec2(abs(n.x) > 0.5 ? p.z : p.x, p.y);
  float lower = 1.0 - filteredBand(st.y, 1.05, 9.0, fw);
  float trim = filteredBand(st.y, 1.05, 1.125, fw);
  vec3 col = mix(vec3(0.930, 0.925, 0.915), vec3(0.640, 0.835, 0.875), lower);
  col = mix(col, vec3(0.36, 0.64, 0.74), trim);
  if (detail) {
    col *= 1.0 + (hash21(floor(st / 0.15) + n.xz * 31.0) - 0.5) * 0.06 * clamp(1.0 - fw / 0.08, 0.0, 1.0);
    col = mix(col, mix(vec3(0.83), vec3(0.88, 0.93, 0.94), lower), filteredGrid(st, 0.15, 0.0022, fw) * 0.85);
  }
  col *= mix(0.80, 1.05, smoothstep(0.0, 2.0, p.y));
  vec2 cornerDist = min(abs(p.xz - ROOM_MIN.xz), abs(p.xz - ROOM_MAX.xz));
  col *= 1.0 - 0.16 * exp(-(abs(n.x) > 0.5 ? cornerDist.y : cornerDist.x) / 0.22) - 0.14 * exp(-p.y / 0.10);
  return col;
}
vec3 tubColor(vec3 p, vec3 n, float fw) {
  vec3 enamel = vec3(0.955, 0.955, 0.965), col;
  if (n.y > 0.5) {
    vec2 edge = min(p.xz - TUB_MIN.xz, TUB_MAX.xz - p.xz);
    float rimDist = min(edge.x, edge.y) - 0.075;
    vec3 waterCol = vec3(0.60, 0.90, 0.93) + vec3(0.32, 0.20, 0.16) * caustics(p.xz * 2.6, uBackdropTime * 0.6) * clamp(1.0 - fw / 0.05, 0.0, 1.0);
    waterCol *= 1.0 - 0.22 * exp(-max(rimDist, 0.0) / 0.035);
    col = mix(enamel * 1.02, waterCol, smoothstep(-fw, fw, rimDist));
  } else {
    float hFrac = (p.y - TUB_MIN.y) / (TUB_MAX.y - TUB_MIN.y);
    col = enamel * mix(0.78, 1.0, smoothstep(0.0, 0.9, hFrac));
    col *= 1.0 - 0.14 * exp(-p.y / 0.07);
    col += vec3(0.05) * smoothstep(0.93, 0.985, hFrac);
    if (n.x > 0.5) col *= 0.93;
  }
  return col;
}
vec4 shelfItems(vec2 st, float fw) {
  float aa = max(fw, 0.0015);
  vec4 acc = vec4(0.0);
#define PUT(dist, rgb) acc = mix(acc, vec4(rgb, 1.0), 1.0 - smoothstep(-aa, aa, dist));
  PUT(sdRoundBox(st, vec2(-0.545, 1.36), vec2(0.007, 0.57), 0.006), vec3(0.80, 0.83, 0.86))
  PUT(sdRoundBox(st, vec2(-0.47, 1.93), vec2(0.085, 0.012), 0.01), vec3(0.82, 0.85, 0.88))
  PUT(sdRoundBox(st, vec2(-0.56, 0.755), vec2(0.012, 0.03), 0.006), vec3(0.76, 0.79, 0.83))
  PUT(sdRoundBox(st, vec2(-0.56, 0.80), vec2(0.085, 0.020), 0.018), vec3(0.84, 0.87, 0.90))
  PUT(sdEllipse(st, vec2(-0.655, 0.80), vec2(0.027, 0.027)), vec3(0.91, 0.93, 0.95))
  PUT(sdEllipse(st, vec2(-0.465, 0.80), vec2(0.027, 0.027)), vec3(0.91, 0.93, 0.95))
  PUT(sdEllipse(st, vec2(-0.655, 0.80), vec2(0.009, 0.009)), vec3(0.92, 0.32, 0.32))
  PUT(sdEllipse(st, vec2(-0.465, 0.80), vec2(0.009, 0.009)), vec3(0.26, 0.52, 0.92))
  PUT(sdRoundBox(st, vec2(-1.23, 0.665), vec2(0.036, 0.105), 0.018), vec3(0.98, 0.60, 0.70))
  PUT(sdRoundBox(st, vec2(-1.23, 0.79), vec2(0.019, 0.024), 0.006), vec3(0.97, 0.97, 0.98))
  PUT(sdRoundBox(st, vec2(-1.105, 0.645), vec2(0.043, 0.085), 0.02), vec3(0.72, 0.64, 0.95))
  PUT(sdRoundBox(st, vec2(-1.105, 0.755), vec2(0.008, 0.03), 0.004), vec3(0.95, 0.95, 0.97))
  PUT(sdRoundBox(st, vec2(-1.085, 0.787), vec2(0.03, 0.008), 0.004), vec3(0.95, 0.95, 0.97))
  PUT(sdEllipse(st, vec2(-0.31, 0.607), vec2(0.064, 0.047)), vec3(1.0, 0.80, 0.22))
  PUT(sdEllipse(st, vec2(-0.268, 0.668), vec2(0.034, 0.034)), vec3(1.0, 0.82, 0.24))
  PUT(sdEllipse(st, vec2(-0.228, 0.664), vec2(0.017, 0.009)), vec3(1.0, 0.50, 0.16))
  PUT(sdEllipse(st, vec2(-0.258, 0.678), vec2(0.0055, 0.0055)), vec3(0.16, 0.12, 0.12))return acc;
}
vec3 traceRoom(vec3 ro, vec3 rd, float fwBias, bool detail, out float t, out bool hitFloor) {
  vec3 dir = rd + (1.0 - abs(sign(rd))) * 1e-5;
  vec3 tWall = (mix(ROOM_MIN, ROOM_MAX, step(0.0, dir)) - ro) / dir;
  t = max(min(tWall.x, min(tWall.y, tWall.z)), 0.3);
  vec3 p = ro + dir * t, col;
  hitFloor = false;
  if (tWall.y < tWall.x && tWall.y < tWall.z) {
    if (dir.y < 0.0) {
      hitFloor = true;
      col = vec3(0.8);
    } else col = vec3(0.97, 0.965, 0.95) * (0.86 + 0.5 * exp(-dot(p.xz - vec2(0.3, 0.6), p.xz - vec2(0.3, 0.6)) / 0.9));
  } else {
    vec3 n = tWall.x < tWall.z ? vec3(-sign(dir.x), 0.0, 0.0) : vec3(0.0, 0.0, -sign(dir.z));
    col = wallColor(p, n, footprint(t, abs(dot(dir, n)), DEFOCUS) + fwBias, detail);
  }
  float tTub;
  vec3 tubN;
  if (intersectBox(ro, dir, TUB_MIN, TUB_MAX, tTub, tubN) && tTub < t) {
    t = tTub;
    hitFloor = false;
    col = tubColor(ro + dir * tTub, tubN, footprint(tTub, abs(dot(dir, tubN)), DEFOCUS) + fwBias);
  }
  float tShelf = (-1.262 - ro.z) / dir.z;
  if (detail && tShelf > 0.0 && tShelf < t && ro.z > -1.262) {
    vec2 st = (ro + dir * tShelf).xy;
    if (st.x > -1.32 && st.x < -0.2 && st.y > 0.5 && st.y < 2.0) {
      vec4 deco = shelfItems(st, footprint(tShelf, 1.0, DEFOCUS) + fwBias);
      col = mix(col, deco.rgb * 0.97, deco.a);
    }
  }
  return col;
}
vec3 floorColor(vec3 p, vec3 rd, float t) {
  float fw = footprint(t, -rd.y, DEFOCUS);
  vec2 st = p.xz + vec2(0.05, 0.02);
  float grout = filteredGrid(st, 0.20, 0.0028, fw);
  vec3 tileCol = vec3(0.690, 0.735, 0.780) * (1.0 + (hash21(floor(st / 0.20)) - 0.5) * 0.05 * clamp(1.0 - fw / 0.1, 0.0, 1.0));
  vec3 col = mix(tileCol, vec3(0.90, 0.92, 0.94), grout * 0.8);
  vec2 edge = min(p.xz - ROOM_MIN.xz, ROOM_MAX.xz - p.xz);
  col *= 1.0 - 0.16 * exp(-min(edge.x, edge.y) / 0.14) - 0.20 * exp(-max(p.z - TUB_MAX.z, 0.0) / 0.10) * step(p.x, TUB_MAX.x + 0.05);
  float fresnel = 0.05 + 0.95 * pow(1.0 - clamp(-rd.y, 0.0, 1.0), 5.0);
  float refl = fresnel * 0.42 * smoothstep(0.055, 0.11, fresnel);
  if (refl > 0.0) {
    float tRefl;
    bool hitFloor;
    col = mix(col, traceRoom(vec3(p.x, 0.002, p.z), vec3(rd.x, -rd.y, rd.z), 0.03, false, tRefl, hitFloor), refl);
  }
  return col;
}
bool floorOccluded(vec3 ro, vec3 rd, float tMax) {
  float t;
  vec3 n;
  return intersectBox(ro, rd + (1.0 - abs(sign(rd))) * 1e-5, TUB_MIN, TUB_MAX, t, n) && t < tMax;
}
vec3 traceEnvironment(vec3 ro, vec3 rd, bool cutFloor) {
  vec3 col = vec3(0.0);
  float tFloor = -ro.y / min(rd.y, -1e-4);
  vec3 hit = ro + rd * tFloor;
  if (cutFloor && ro.y > 0.0 && rd.y < -1e-4 && onFloorDisk(hit) && all(greaterThan(hit.xz, ROOM_MIN.xz)) && all(lessThan(hit.xz, ROOM_MAX.xz)) && !floorOccluded(ro, rd, tFloor)) hitFloorDisk = true;
  else {
    float t;
    bool hitFloor;
    col = traceRoom(ro, rd, 0.0, true, t, hitFloor);
    if (hitFloor && ro.y > 0.0) col = floorColor(ro + rd * t, rd, t);
    else if (hitFloor) col = vec3(0.86, 0.88, 0.90);
  }
  return col;
}
vec3 applyAtmosphere(vec3 col, vec3 rd, vec2 fragCoord) {
  vec2 st = fragCoord / uResolution;
  float n0 = valueNoise(vec2(st.x * 2.6 + uBackdropTime * 0.02 + 0.25 * sin(st.y * 5.0 - uBackdropTime * 0.07), st.y * 2.0 - uBackdropTime * 0.06));
  float steam = (0.10 + 0.16 * uRain) * smoothstep(0.15, 1.0, st.y) * (0.45 + 0.9 * n0);
  return mix(col, vec3(0.96, 0.97, 0.98), steam);
}
#endif
#if SCENE == 2
const float DEFOCUS = 0.02;
vec3 neonPalette(float h) {
  return h < 0.27 ? vec3(1.0, 0.20, 0.50) : h < 0.54 ? vec3(0.13, 0.78, 1.0) : h < 0.74 ? vec3(1.0, 0.58, 0.18) : h < 0.88 ? vec3(0.62, 0.36, 1.0) : vec3(1.0, 0.92, 0.78);
}
vec3 bokehLights(float az, float el, float stretch) {
  vec3 acc = vec3(0.0);
  const float count = 64.0, cellW = 6.2831853 / count;
  float cellF = az / cellW, cell = floor(cellF), side = fract(cellF) > 0.5 ? 1.0 : -1.0;
  for (int layer = 0; layer < 3; layer++) {
    float elBase = layer == 0 ? 0.008 : layer == 1 ? 0.07 : 0.16, elRange = layer == 0 ? 0.05 : layer == 1 ? 0.08 : 0.15;
    if (el < elBase - 0.026 || (stretch == 0.0 && el > elBase + elRange + 0.026)) continue;
    for (int k = 0; k < 2; k++) {
      float id = cell + float(k) * side;
      vec2 key = vec2(mod(id, count), float(layer));
      uint h = hashU32(key + 9.2);
      if (float(h & 1023u) < (layer == 0 ? 123.0 : layer == 1 ? 256.0 : 460.0)) continue;
      float az0 = (id + 0.1 + 0.8 * float((h >> 10) & 1023u) / 1023.0) * cellW;
      if (abs(az - az0) > 0.0255) continue;
      uint h2 = hashU32(key + 3.7);
      float el0 = elBase + elRange * float((h >> 20) & 1023u) / 1023.0;
      float radius = 0.008 + 0.017 * float(h2 & 1023u) / 1023.0;
      float dy = el - el0, fade = 1.0;
      if (stretch > 0.0 && dy > 0.0) {
        fade = exp(-dy * 3.2);
        dy /= 1.0 + stretch;
      }
      float d = length(vec2(az - az0, dy));
      float disc = (1.0 - smoothstep(radius * 0.80, radius, d)) * (0.66 + 0.34 * smoothstep(radius * 0.45, radius * 0.8, d));
      acc += neonPalette(float((h2 >> 10) & 1023u) / 1023.0) * disc * fade * (0.55 + 1.25 * float((h2 >> 20) & 1023u) / 1023.0);
    }
  }
  return acc;
}
vec3 neonSigns(float az, float el, float stretch) {
  vec3 acc = vec3(0.0);
  if (el < 0.08 || (stretch == 0.0 && el > 0.42)) return acc;
  const float count = 30.0, cellW = 6.2831853 / count;
  float cellF = az / cellW, cell = floor(cellF), side = fract(cellF) > 0.5 ? 1.0 : -1.0;
  for (int k = 0; k < 2; k++) {
    float id = cell + float(k) * side;
    uint h = hashU32(vec2(mod(id, count), 4.4));
    if (float(h & 255u) < 56.0) continue;
    float r1 = float((h >> 8) & 255u) / 255.0, r2 = float((h >> 16) & 255u) / 255.0;
    float az0 = (id + 0.2 + 0.6 * r1) * cellW, el0 = 0.17 + 0.12 * r2;
    vec2 halfSize = vec2(0.010 + 0.008 * r2, 0.045 + 0.04 * r1);
    float dy = el - el0, fade = 1.0;
    if (stretch > 0.0 && dy > 0.0) {
      fade = exp(-dy * 2.4);
      dy /= 1.0 + stretch;
    }
    float d = sdRoundBox(vec2(az, dy + el0), vec2(az0, el0), halfSize, 0.008);
    acc += neonPalette(float(h >> 24) / 255.0) * ((1.0 - smoothstep(-0.008, 0.008, d)) * 1.5 + exp(-max(d, 0.0) * 34.0) * 0.30) * fade;
  }
  return acc;
}
vec3 nightSkyGradient(float el) {
  return mix(vec3(0.105, 0.070, 0.180), vec3(0.022, 0.026, 0.066), smoothstep(-0.02, 0.6, el));
}
vec3 skyColor(vec3 rd) {
  float el = asin(clamp(rd.y, -1.0, 1.0)), az = atan(rd.x, rd.z);
  vec3 col = nightSkyGradient(el);
  float bx = az / 0.17, bldg = floor(bx);
  float roofEl = 0.15 + 0.30 * hash21(vec2(bldg, 2.0)) * (0.5 + 0.5 * hash21(vec2(floor(bx * 0.37), 5.0)));
  float edgeDist = min(fract(bx), 1.0 - fract(bx)) * 0.17;
  float mask = (1.0 - smoothstep(roofEl - 0.010, roofEl + 0.010, el)) * smoothstep(0.0, 0.010, edgeDist);
  vec3 facade = mix(vec3(0.040, 0.040, 0.078), vec3(0.070, 0.052, 0.110), hash21(vec2(bldg, 8.0)));
  vec2 win = vec2(az / 0.0125, el / 0.019), winCell = floor(win), winF = abs(fract(win) - 0.5);
  float lit = step(0.76, hash21(winCell + bldg * 13.0)) * (1.0 - smoothstep(0.05, 0.42, winF.x)) * (1.0 - smoothstep(0.04, 0.42, winF.y));
  facade += mix(vec3(0.60, 0.42, 0.22), vec3(0.30, 0.42, 0.60), step(0.8, hash21(winCell + 3.0))) * lit * 0.42;
  col = mix(col, facade, mask);
  col += bokehLights(az, el, 0.0) + neonSigns(az, el, 0.0);
  return mix(col, vec3(0.16, 0.11, 0.25), exp(-max(el, 0.0) * 9.0) * 0.55);
}
vec3 floorColor(vec3 p, vec3 rd, float t) {
  float fw = footprint(t, -rd.y, DEFOCUS);
  float detail = clamp(1.0 - fw / 0.06, 0.0, 1.0);
  float n0 = detail > 0.0 ? valueNoise(p.xz * 26.0) : 0.5;
  vec3 col = vec3(0.040, 0.043, 0.062) * (0.8 + 0.4 * n0 * detail);
  float stripe = filteredLines(p.x + 0.42, 0.84, 0.21, fw) * filteredBand(p.z, -3.3, -1.25, fw);
  col = mix(col, vec3(0.26, 0.27, 0.32) * (0.75 + 0.35 * n0), stripe * 0.75);
  float puddle = smoothstep(0.40, 0.66, valueNoise(p.xz * 1.5 + 3.0) * 0.8 + 0.1 + 0.1 * sin(p.x * 9.0 + 2.0 * sin(p.z * 7.0)));
  float el = asin(clamp(-rd.y, 0.0, 1.0)), az = atan(rd.x, rd.z) + (n0 - 0.5) * 0.03 * (1.0 - 0.7 * puddle);
  float fresnel = (0.05 + 0.95 * pow(1.0 - clamp(-rd.y, 0.0, 1.0), 4.0)) * mix(0.45, 0.95, puddle);
  col = mix(col, nightSkyGradient(el) + bokehLights(az, el, 6.0) + neonSigns(az, el, 5.0), fresnel);
  if (uRain > 0.0 && detail > 0.0) {
    vec2 cellF = p.xz / 0.17, cell = floor(cellF);
    vec2 rnd = hash22(cell);
    float phase = uBackdropTime * (0.8 + 0.5 * rnd.x) + rnd.y, age = fract(phase);
    float ripple = exp(-pow((length(fract(cellF) - 0.5 - (rnd - 0.5) * 0.5) * 0.17 - age * 0.05) / 0.003, 2.0)) * (1.0 - age) * (1.0 - age) * step(0.62, hash21(cell + floor(phase) * 7.0));
    col += vec3(0.22, 0.26, 0.40) * ripple * detail * uRain;
  }
  return mix(col, vec3(0.115, 0.080, 0.185), 1.0 - exp(-t / 30.0));
}
vec3 traceEnvironment(vec3 ro, vec3 rd, bool cutFloor) {
  vec3 col = vec3(0.0);
  if (ro.y > 0.0 && rd.y < -1e-4) {
    float t = -ro.y / rd.y;
    vec3 p = ro + rd * t;
    if (cutFloor && onFloorDisk(p)) hitFloorDisk = true;
    else col = floorColor(p, rd, t);
  } else col = skyColor(rd.y < 0.0 ? vec3(rd.x, -rd.y, rd.z) : rd);
  return col;
}
bool floorOccluded(vec3 ro, vec3 rd, float tMax) {
  return false;
}
vec3 applyAtmosphere(vec3 col, vec3 rd, vec2 fragCoord) {
  if (uRain > 0.0) {
    vec2 st = fragCoord / uResolution.y;
    vec2 q = vec2((st.x + st.y * 0.12) * 110.0, st.y * 4.0 + uBackdropTime * 3.6);
    float h = hash21(vec2(floor(q.x), floor(q.y + hash21(vec2(floor(q.x), 1.0)) * 7.0)));
    float streak = step(0.94, h) * (1.0 - smoothstep(0.0, 0.5, abs(fract(q.x) - 0.5)));
    col += vec3(0.22, 0.24, 0.36) * streak * 0.20 * uRain;
  }
  return col;
}
#endif
#if SCENE == 3
const float DEFOCUS = 0.014;
const float POOL_EDGE_Z = -0.60, COPING_WIDTH = 0.17, POOL_FAR_Z = -17.0;
vec3 daySkyGradient(float el) {
  return mix(vec3(0.70, 0.88, 1.0), vec3(0.20, 0.52, 0.96), smoothstep(0.0, 0.85, el));
}
vec3 skyColor(vec3 rd) {
  float el = asin(clamp(rd.y, -1.0, 1.0)), az = atan(rd.x, rd.z);
  vec3 col = daySkyGradient(el);
  if (el > 0.05 && el < 0.60) {
    float cloud = smoothstep(0.46, 0.70, fbm(vec2(az * 1.7, el * 6.5) + 4.0));
    col = mix(col, vec3(1.0), cloud * smoothstep(0.05, 0.14, el) * (1.0 - smoothstep(0.30, 0.60, el)) * 0.9);
  }
  if (el < 0.16) {
    float hedgeEl = 0.112 + 0.022 * valueNoise(vec2(az * 13.0, 2.0)) + 0.010 * valueNoise(vec2(az * 31.0, 7.0));
    vec3 hedgeCol = mix(vec3(0.20, 0.44, 0.25), vec3(0.38, 0.62, 0.32), valueNoise(vec2(az * 24.0, el * 34.0)) * 0.65 + valueNoise(vec2(az * 55.0, el * 70.0)) * 0.35);
    hedgeCol *= mix(0.80, 1.06, smoothstep(0.06, 0.13, el));
    col = mix(col, hedgeCol, 1.0 - smoothstep(hedgeEl - 0.014, hedgeEl + 0.014, el));
    col = mix(col, vec3(0.97, 0.96, 0.93) * mix(0.86, 1.0, smoothstep(0.0, 0.06, el)), 1.0 - smoothstep(0.058, 0.064, el));
  }
  return col;
}
vec3 floorColor(vec3 p, vec3 rd, float t) {
  float fw = footprint(t, -rd.y, DEFOCUS);
  float detail = clamp(1.0 - fw / 0.08, 0.0, 1.0);
  vec2 st = p.xz + vec2(0.17, 0.05);
  float grout = filteredGrid(st, 0.45, 0.0028, fw);
  vec3 deck = vec3(0.905, 0.865, 0.790) * (1.0 + (hash21(floor(st / 0.45)) - 0.5) * 0.07 * clamp(1.0 - fw / 0.2, 0.0, 1.0)) * (0.955 + 0.09 * valueNoise(p.xz * 34.0) * detail);
  deck = mix(deck, vec3(0.66, 0.62, 0.56), grout * 0.75);
  float coping = filteredBand(p.z, POOL_EDGE_Z - COPING_WIDTH, POOL_EDGE_Z, fw);
  vec3 copingCol = vec3(0.975, 0.97, 0.955) * (1.0 - 0.10 * filteredLines(p.x + 0.2, 0.6, 0.002, fw)) * (1.0 - 0.07 * smoothstep(POOL_EDGE_Z - 0.02, POOL_EDGE_Z, p.z));
  vec3 col = mix(deck, copingCol, coping);
  float inPool = filteredBand(p.z, POOL_FAR_Z, POOL_EDGE_Z - COPING_WIDTH, fw);
  if (inPool > 0.0) {
    float depth = smoothstep(0.0, 7.0, POOL_EDGE_Z - COPING_WIDTH - p.z);
    vec3 waterCol = mix(vec3(0.34, 0.86, 0.90), vec3(0.07, 0.50, 0.82), depth);
    vec2 wp = p.xz + 0.03 * vec2(sin(p.z * 9.0 + uBackdropTime * 1.3), sin(p.x * 8.0 - uBackdropTime * 1.1));
    waterCol *= 1.0 - 0.13 * filteredGrid(wp, 0.25, 0.007, fw) * (1.0 - depth);
    waterCol += vec3(0.60, 0.52, 0.40) * caustics(p.xz * 1.5, uBackdropTime * 0.8) * clamp(1.0 - fw / 0.16, 0.0, 1.0) * (1.0 - 0.55 * depth);
    float fresnel = 0.02 + 0.98 * pow(1.0 - clamp(-rd.y, 0.0, 1.0), 5.0);
    waterCol = mix(waterCol, daySkyGradient(asin(clamp(-rd.y, 0.0, 1.0))), fresnel * 0.8);
    vec2 sparkF = p.xz * vec2(7.0, 3.0), sparkCell = floor(sparkF);
    vec2 rnd = hash22(sparkCell);
    float spark = smoothstep(0.86, 1.0, sin(uBackdropTime * (2.0 + 3.0 * rnd.x) + rnd.y * 6.28)) * step(0.6, rnd.x);
    waterCol += vec3(1.0) * spark * (1.0 - smoothstep(0.0, 0.32, length(fract(sparkF) - 0.5 - (rnd - 0.5) * 0.4))) * 0.9 * clamp(1.0 - fw / 0.5, 0.0, 1.0);
    waterCol *= 1.0 - 0.34 * exp(-(POOL_EDGE_Z - COPING_WIDTH - p.z) / 0.045);
    vec2 ringP = p.xz - vec2(-1.37 + 0.06 * sin(uBackdropTime * 0.21), -3.16 + 0.05 * sin(uBackdropTime * 0.17 + 1.0));
    float ringR = length(ringP), aa = fw + 0.004;
    float ring = (1.0 - smoothstep(0.225 - aa, 0.225 + aa, ringR)) * smoothstep(0.115 - aa, 0.115 + aa, ringR);
    vec3 ringCol = mix(vec3(0.97, 0.97, 0.96), vec3(0.96, 0.33, 0.30), smoothstep(-0.25, 0.25, sin(atan(ringP.y, ringP.x) * 4.0 + 0.6 + uBackdropTime * 0.05) / max(aa * 14.0, 0.2)));
    ringCol *= 0.84 + 0.22 * (1.0 - abs(ringR - 0.17) / 0.055);
    waterCol *= 1.0 - 0.20 * (1.0 - smoothstep(0.225, 0.29, length(ringP - vec2(0.03, 0.02))));
    waterCol = mix(waterCol, ringCol, ring);
    col = mix(col, waterCol, inPool);
  }
  return mix(col, vec3(0.80, 0.90, 0.96), (1.0 - exp(-t / 60.0)) * 0.8);
}
vec3 traceEnvironment(vec3 ro, vec3 rd, bool cutFloor) {
  vec3 col = vec3(0.0);
  if (ro.y > 0.0 && rd.y < -1e-4) {
    float t = -ro.y / rd.y;
    vec3 p = ro + rd * t;
    if (cutFloor && onFloorDisk(p)) hitFloorDisk = true;
    else col = floorColor(p, rd, t);
  } else col = skyColor(rd.y < 0.0 ? vec3(rd.x, -rd.y, rd.z) : rd);
  return col;
}
bool floorOccluded(vec3 ro, vec3 rd, float tMax) {
  return false;
}
vec3 applyAtmosphere(vec3 col, vec3 rd, vec2 fragCoord) {
  return col;
}
#endif
`,bo=`
varying vec3 vRayDir;
void main() {
  gl_Position = vec4(position.xy, 0.0, 1.0);
  vec4 farPt = inverse(projectionMatrix) * vec4(position.xy, 1.0, 1.0);
  vRayDir = transpose(mat3(viewMatrix)) * (farPt.xyz / farPt.w);
}
`,xo=`
${yo}uniform float uFloorFade;
varying vec3 vRayDir;
void main() {
#if SCENE == 0
  gl_FragColor = vec4(studioGradient(gl_FragCoord.xy), 1.0);
#else
  vec3 rd = normalize(vRayDir);
  vec3 col = traceEnvironment(cameraPosition, rd, uFloorFade <= 0.0);
  gl_FragColor = vec4(hitFloorDisk ? col : applyAtmosphere(col, rd, gl_FragCoord.xy), 1.0);
#endif
}
`,So=`
// Smooth noise, -1 to 1 (also used for the grain of fuzzy fabrics).
float valueNoise(vec2 q) {
  vec2 cell = floor(q), f = fract(q);
  f = f * f * (3.0 - 2.0 * f);
  vec4 corner = fract(sin(vec4(dot(cell, vec2(127.1, 311.7)), dot(cell + vec2(1.0, 0.0), vec2(127.1, 311.7)), dot(cell + vec2(0.0, 1.0), vec2(127.1, 311.7)), dot(cell + vec2(1.0, 1.0), vec2(127.1, 311.7)))) * 43758.5453);
  return mix(mix(corner.x, corner.y, f.x), mix(corner.z, corner.w, f.x), f.y) * 2.0 - 1.0;
}
// A vein's profile: d is the distance from its center line (m), width its half width, and strength (0 to 1)
// thins it out to nothing. A vein lies under the skin, so it has no edge: it fades out from its center line to
// well past its width.
float veinAt(float d, float width, float strength) {
  return (1.0 - smoothstep(0.0, width * (0.7 + 1.1 * strength), abs(d))) * smoothstep(0.0, 0.35, strength);
}
// Veins vary along their length with a few sine waves. All veins share the waves (wave = sin, cos of the same
// arguments) and differ by a phase, which keeps the cost the same however many veins there are.
vec3 veinWaves(vec3 waveSin, vec3 waveCos, float seed) {
  vec3 phase = seed * vec3(1.0, 2.3, 4.1);
  return waveSin * cos(phase) + waveCos * sin(phase);
}
// A vein on the foot running along z, at x = line, shown between z0 and z1 and in irregular stretches.
float footVein(vec2 q, float line, float z0, float z1, vec3 waves) {
  float shown = smoothstep(z0, z0 + 0.012, q.y) * (1.0 - smoothstep(z1 - 0.012, z1, q.y));
  return veinAt(q.x - line, 0.0014, shown * (0.55 + 0.6 * waves.x * waves.y));
}
// A vein on the leg at angle "around" the leg's axis, shown between heights y0 and y1: it meanders by the first
// set of waves and comes and goes by the second.
float legVein(float y, float turn, float radius, float y0, float y1, vec3 meander, vec3 stretch) {
  turn -= 6.2832 * floor(turn / 6.2832 + 0.5) + dot(vec3(0.07, 0.04, 0.02), meander);
  float shown = smoothstep(y0, y0 + 0.04, y) * (1.0 - smoothstep(y1 - 0.05, y1, y));
  return veinAt(turn * radius, 0.0021, shown * (0.5 + 0.65 * stretch.x * stretch.y));
}
// One way out, at the end: with a return inside the nested branches, the shader compiler some browsers use
// (Direct3D's) warned that the result might not be set.
float skinVeins(vec3 p, vec3 n) {
  float vein = 0.0;
  if (p.y < 0.1) {
    if (n.y >= 0.05 && p.z >= 0.03 && p.z <= 0.155) {
      // Nothing runs straight: the whole layout is bent by noise first.
      vec2 q = p.xz + vec2(0.0028 * valueNoise(p.xz * 70.0), 0.0025 * valueNoise(p.zx * 60.0 + 9.0)) + 0.0009 * sin(p.zx * vec2(410.0, 370.0));
      vec3 along = q.y * vec3(61.0, 27.0, 0.0), alongSin = sin(along), alongCos = cos(along);
      // The arch across the instep, then the veins that leave it toward the toes and toward the ankle.
      float across = q.x - 0.002;
      float arch = 0.130 - 18.0 * across * across;
      vein = veinAt((q.y - arch) / sqrt(1.0 + 1296.0 * across * across), 0.0014, step(abs(across), 0.034) * (0.6 + 0.6 * sin(q.x * 95.0) * sin(q.x * 41.0 + 2.0)));
      float ahead = step(arch, q.y), behind = 1.0 - ahead;
      // The branches toward the toes fade out well before the toes begin.
      float toToes = q.y - 0.13;
      vein = max(vein, ahead * max(max(footVein(q, -0.0200 + 0.08 * toToes, 0.10, 0.150, veinWaves(alongSin, alongCos, 1.0)), footVein(q, 0.0005 + 0.09 * toToes, 0.10, 0.151, veinWaves(alongSin, alongCos, 2.0))), max(footVein(q, 0.0165 + 0.12 * toToes, 0.10, 0.146, veinWaves(alongSin, alongCos, 3.0)), footVein(q, 0.0320 + 0.16 * toToes, 0.09, 0.138, veinWaves(alongSin, alongCos, 4.0)))));
      float toAnkle = 0.123 - q.y;
      vein = max(vein, behind * max(footVein(q, -0.0300 + 0.06 * toAnkle + 1.1 * toAnkle * toAnkle, 0.035, 0.128, veinWaves(alongSin, alongCos, 5.0)), max(footVein(q, -0.0060 + 0.05 * toAnkle, 0.06, 0.143, veinWaves(alongSin, alongCos, 6.0)), footVein(q, 0.0330 + 0.12 * toAnkle, 0.06, 0.128, veinWaves(alongSin, alongCos, 7.0)))));
      vein *= smoothstep(0.05, 0.4, n.y);
    }
  } else {
    // Around the leg's axis: 0 is the outer side, a quarter turn the front, half a turn the inner side.
    vec2 axis = vec2(0.004 - 0.005 * p.y, 0.004 + 0.029 * p.y);
    vec2 out2 = p.xz - axis;
    float angle = atan(out2.y, out2.x), radius = length(out2);
    vec3 bend = p.y * vec3(23.0, 57.0, 131.0), bendSin = sin(bend), bendCos = cos(bend);
    vec3 come = p.y * vec3(14.0, 5.3, 0.0), comeSin = sin(come), comeCos = cos(come);
    // Up the inner side from ankle to thigh, up the back of the calf, across the back of the knee, and on the
    // front and the outer side of the thigh.
    vein = legVein(p.y, angle - 2.95 - 0.35 * sin(6.0 * (p.y - 0.33)), radius, 0.085, 0.84, veinWaves(bendSin, bendCos, 1.0), veinWaves(comeSin, comeCos, 1.0));
    vein = max(vein, legVein(p.y, angle + 1.5 - 0.55 * (1.0 - smoothstep(0.08, 0.25, p.y)), radius, 0.09, 0.47, veinWaves(bendSin, bendCos, 2.0), veinWaves(comeSin, comeCos, 2.0)));
    vein = max(vein, legVein(p.y, angle + 1.15 + 6.0 * (p.y - 0.44), radius, 0.43, 0.58, veinWaves(bendSin, bendCos, 3.0), veinWaves(comeSin, comeCos, 3.0)));
    vein = max(vein, legVein(p.y, angle - 2.25 - 0.2 * sin(9.0 * p.y), radius, 0.56, 0.86, veinWaves(bendSin, bendCos, 4.0), veinWaves(comeSin, comeCos, 4.0)));
    vein = max(vein, legVein(p.y, angle - 0.35 - 2.0 * (p.y - 0.6), radius, 0.6, 0.85, veinWaves(bendSin, bendCos, 5.0), veinWaves(comeSin, comeCos, 5.0)));
  }
  return vein;
}
vec2 toeNailCoord(vec3 p) {
  vec2 best = vec2(9.0);
  for (int i = 0; i < 5; i++) {
    vec3 d = p - uNailCenter[i].xyz;
    vec2 q = vec2(dot(d, cross(uNailNormal[i], uNailForward[i].xyz)) * uNailCenter[i].w, dot(d, uNailForward[i].xyz) * uNailForward[i].w);
    // Only near the nail's own plane: the front of the toe just below it is not nail.
    if (dot(q, q) < dot(best, best) && dot(d, uNailNormal[i]) > -0.0008 - 0.3 / uNailCenter[i].w) best = q;
  }
  return best;
}
float toeCap(vec3 p) {
  float x = p.x + 0.03;
  return p.z - 0.150 + 0.25 * x + 1.5 * x * x + 0.35 * (p.y - 0.03);
}
float toeSeam(vec3 p) {
  // The line of the toes' tips, a little back from them: level across the first two toes, then slanting back
  // along the smaller ones, and curving around the big toe's inner side.
  float x = p.x + 0.03;
  float inner = min(x, 0.0), outer = x - 0.029;
  return p.z - 0.2068 + 12.0 * inner * inner + 0.47 * (outer + sqrt(outer * outer + 0.000036));
}
`,Co=.55,wo=.05,To=.35,Eo=W.ankle[1],Do=.05,Oo=`smoothstep(${Eo.toFixed(4)}, ${(Eo+Do).toFixed(4)}, vRestPos.y)`,ko=.97,Ao=`
uniform vec3 uRoomLight;
vec3 roomLight(float ndl, float lit) {
  return mix(uRoomLight, vec3(1.0), smoothstep(-0.9, 0.6, ndl) * mix(0.4, 1.0, lit));
}
`,jo=.03,Mo=.05,No=.3,Po=.5,Fo=[.01,.05],Io=.004,Lo=(e,t,n)=>t-(e-.066)*.3346+(n-.04)*.0157,Ro=(e,t,n)=>e+(t-.066)*.3346-(n-.04)*.0157,zo=e=>`${e}.y - 0.3346 * (${e}.x - 0.066) + 0.0157 * (${e}.z - 0.04)`,Bo=zo(`position`),Vo=`
uniform mat4 uRestFromWorld;
uniform float uLidR[32];
uniform vec2 uLidC;
bool seenThroughTop(vec3 worldPos, float fadeStart) {
  vec3 eye = (uRestFromWorld * vec4(cameraPosition, 1.0)).xyz, at = (uRestFromWorld * vec4(worldPos, 1.0)).xyz;
  float eyeHeight = ${zo(`eye`)}, atHeight = ${zo(`at`)};
  float lid = max(fadeStart, atHeight + ${Io.toFixed(4)});
  if (eyeHeight <= lid) return false;
  vec2 across = mix(eye, at, (eyeHeight - lid) / (eyeHeight - atHeight)).xz - uLidC;
  float turn = (atan(across.y, across.x) / 6.2831853 + 0.5) * 32.0;
  int bin = int(mod(floor(turn), 32.0));
  float reach = mix(uLidR[bin], uLidR[bin == 31 ? 0 : bin + 1], fract(turn));
  float under = smoothstep(${Fo[0].toFixed(3)}, ${Fo[1].toFixed(3)}, lid - atHeight);
  return length(across) < reach * mix(${ko.toFixed(3)}, 1.0, under);
}
`,Ho=e=>`if (uClip * (${e}.z - ${Ta.cut.toFixed(4)}) > 0.0003 && ${e}.y < ${Ta.maxY.toFixed(4)}) discard;`,Uo=`
uniform float uCuffY, uCuffBulge;
float cuffProfile(float dy) {
  float bulge = ${Ct.bulge} * exp(-pow((dy - ${Ct.bulgeAt}) / ${Ct.bulgeSpread}, 2.0));
  float dent = -${Ct.dent} * smoothstep(${Ct.dentFrom}, ${Ct.dentFull}, dy) * (1.0 - smoothstep(${Ct.dentEdge[0]}, ${Ct.dentEdge[1]}, dy));
  return (bulge + dent) * uCuffBulge;
}
float pressCuff(float restY, vec3 tang, inout vec3 p, inout vec3 n) {
  float dy = restY - uCuffY;
  float off = cuffProfile(dy);
  float slope = (cuffProfile(dy + 0.0008) - cuffProfile(dy - 0.0008)) / 0.0016;
  p += n * off;
  n = normalize(n - tang * slope);
  return off;
}
`,Wo=`
invariant gl_Position;
${Cn}${Uo}attribute vec3 legTangent;
attribute float stretch;
attribute vec2 skinFx;
attribute float toeShade;
attribute vec4 under;
uniform float uIsSkin, uUnder, uTowardEye;
varying vec3 vWorldPos, vNormal, vTangent, vRestPos, vRestNormal;
varying vec2 vUv, vSkinFx;
varying float vStretch, vTangentShift, vFadeHeight, vBetweenToes, vCover;
void main() {
  mat3 jac;
  // Skin under a stocking takes the shape the fabric presses it into (see fitUnderStocking).
  vec3 p = skinPosition(position + under.xyz * uUnder, jac);
  vec3 n = skinNormal(jac, normal), tang = normalize(jac * legTangent);
  vec3 rest = position;
  if (uIsSkin < 0.5) rest += normal * pressCuff(position.y, tang, p, n);
  vec4 world = modelMatrix * vec4(p, 1.0);
  vWorldPos = world.xyz;
  vNormal = normalize(mat3(modelMatrix) * n);
  vTangent = normalize(mat3(modelMatrix) * tang);
  vTangentShift = abs(vTangent.y - legTangent.y);
  vRestPos = rest;
  vFadeHeight = ${Bo};
  vRestNormal = normal;
  vUv = uv;
  vSkinFx = skinFx;
  vStretch = stretch;
  vBetweenToes = toeShade;
  vCover = under.w;
  // uTowardEye draws the surface nearer in depth (further away when negative) without moving it on screen: by
  // that much along its normal, so more along the line of sight where it is seen at a slant, up to 2 mm.
  vec3 toEye = normalize(cameraPosition - world.xyz);
  world.xyz += toEye * (sign(uTowardEye) * min(abs(uTowardEye) / max(abs(dot(vNormal, toEye)), 0.02), 0.002));
  gl_Position = projectionMatrix * viewMatrix * world;
#ifdef FAR_PLANE
  // Drawn at the far end of the depth range, to take a depth that was laid down back out again.
  gl_Position.z = gl_Position.w;
#endif
}
`,Go=`
uniform float uFadeStart, uFadeEnd, uOpacity, uClip, uMirrorFlipY;
varying vec3 vRestPos, vWorldPos;
varying float vFadeHeight;
${Vo}void main() {
  ${Ho(`vRestPos`)}
  // What lays down its depth with the rest of the leg is what is solid, or about to be (the band above the
  // ankle). That leaves out whatever of the leg's outside, above that band, the eye would only see through the
  // leg's own top: it is not drawn at all. (In the floor's reflection the eye is not where the camera is: no
  // lid there.) And it leaves out what is seen through: the top that fades out, and the leg's all but invisible
  // inside above the band. Those are drawn after both legs. CURTAIN is all of the leg but its solid
  // outside: whatever the eye sees the solid leg through, where it does. See addSeenThrough in createStage.
  //
  // The passes that write a color write its alpha alone: how much of the solid leg behind shows. All of it to
  // begin with, and through a part of the curtain (VEIL) as much as that part has faded out: nothing through
  // the leg's inside below the fade, all of it through what has faded out altogether.
  bool aboveAnkle = ${Oo} >= 1.0;
#if defined(CURTAIN)
  if (gl_FrontFacing && vFadeHeight <= uFadeStart) discard;
#else
  if (vFadeHeight > uFadeStart) discard;
  if (aboveAnkle && (!gl_FrontFacing || (uMirrorFlipY > 0.0 && seenThroughTop(vWorldPos, uFadeStart)))) discard;
#endif
#ifdef VEIL
  float shows = !gl_FrontFacing && vFadeHeight <= uFadeStart ? 0.0 : smoothstep(uFadeStart, uFadeEnd, vFadeHeight);
  gl_FragColor = vec4(0.0, 0.0, 0.0, shows * uOpacity);
#else
  gl_FragColor = vec4(0.0, 0.0, 0.0, 1.0);
#endif
}
`,Ko=`
uniform vec3 uKeyDir, uKeyColor, uRimDir, uRimColor, uFillTop, uFillBottom;
uniform vec3 uRim2Dir, uRim2Color, uEnvLo, uEnvHi, uEnvAColor, uEnvADir, uEnvBColor, uEnvBDir;
uniform float uCaustic, uMirrorFlipY, uMirrorFalloff;
uniform vec3 uSkinLit, uSkinShade, uSkinScatter;
uniform vec3 uDye, uDye2, uSheenColor, uShade;
uniform float uStripe, uDenier, uPattern, uGloss, uCuffY, uHasCuff, uIsSkin, uThrough, uSheenAmount;
uniform float uCuffStyle, uBand, uGarter, uUnder, uOverlay, uClip, uToe, uCover;
uniform float uPrint, uMirror;
uniform vec4 uMatWet;
uniform vec4 uMatKnit;
uniform vec4 uSecret;
uniform vec4 uWetDye;
uniform sampler2D uKnitTex, uWetMap, uDecalAtlas;
uniform vec2 uWetMapSlot;
uniform float uFadeStart, uFadeEnd, uTime, uOpacity, uInto;
uniform highp sampler2DShadow uCastShadowMap;
uniform sampler2D uCastShadowCover;
uniform mat4 uCastShadowMatrix;
uniform float uCastShadowStrength, uCastShadowTexel, uCastShadowDepth;
uniform float uHighlightFalloff, uKnitMean;
uniform vec4 uNailCenter[5], uNailForward[5];
uniform vec3 uNailNormal[5];
varying vec3 vWorldPos, vNormal, vTangent, vRestPos, vRestNormal;
varying vec2 vUv, vSkinFx;
varying float vStretch, vTangentShift, vFadeHeight, vBetweenToes, vCover;
float aaStep(float edge, float x) {
  float w = fwidth(x) * 0.75;
  return smoothstep(edge - w, edge + w, x);
}
${vo}// How much of the light the other leg takes at one point of its shadow map: whether it is in the light's way
// (the map's depth), times how solid it is there (the map's color: see CASTER_COVER_FRAGMENT_SHADER), so that the
// shadow of a leg's top fades out with it.
float castShadowAt(vec2 at, float ref) {
  vec2 cover = textureLod(uCastShadowCover, at, 0.0).rg;
  return (1.0 - texture(uCastShadowMap, vec3(at, ref))) * cover.r / max(cover.g, 0.004);
}
// The shadow map's color at one of its smaller, blurred levels, read smoothly: as a curve through the texels
// around the point (a cubic B-spline, from four lookups that the sampler blends), not as straight pieces between
// them, whose corners show as steps along a shadow's edge.
vec3 castCoverSmooth(vec2 at, int level) {
  vec2 size = vec2(textureSize(uCastShadowCover, level));
  vec2 texel = at * size - 0.5, f = fract(texel);
  texel -= f;
  vec2 f2 = f * f, f3 = f2 * f;
  vec2 w0 = (1.0 - 3.0 * f + 3.0 * f2 - f3) / 6.0, w1 = (4.0 - 6.0 * f2 + 3.0 * f3) / 6.0;
  vec2 w3 = f3 / 6.0, w2 = 1.0 - w0 - w1 - w3;
  vec2 near = w0 + w1, far = w2 + w3;
  vec2 atNear = (texel - 0.5 + w1 / near) / size, atFar = (texel + 1.5 + w3 / far) / size;
  float lod = float(level);
  vec3 top = mix(textureLod(uCastShadowCover, vec2(atFar.x, atNear.y), lod).rgb, textureLod(uCastShadowCover, atNear, lod).rgb, near.x);
  vec3 bottom = mix(textureLod(uCastShadowCover, atFar, lod).rgb, textureLod(uCastShadowCover, vec2(atNear.x, atFar.y), lod).rgb, near.x);
  return mix(bottom, top, near.y);
}
// The other leg's shadow here. In a dark room it is a dark shadow (see roomLight), and gets a soft edge
// (wide): from the map's color alone, read where it is blurred (SOFT_SHADOW_LEVEL: how solid the leg is all
// around the point, which is how much light it takes, and how near the light it is there), for a point that
// lies behind the leg by more than a little (SOFT_SHADOW_BEHIND). The edge of a shadow as faint as the lilac
// studio's needs no more than it has.
float castShadow(bool wide) {
  if (uCastShadowStrength < 0.004) return 0.0;
  vec4 sc = uCastShadowMatrix * vec4(vWorldPos, 1.0);
  if (sc.x <= 0.0 || sc.x >= 1.0 || sc.y <= 0.0 || sc.y >= 1.0) return 0.0;
  if (wide) {
    vec3 around = castCoverSmooth(sc.xy, 3 + int(round(log2(uCastShadowTexel * 1024.0))));
    float behind = (sc.z - (1.0 - around.b / max(around.g, 0.004))) * uCastShadowDepth;
    return around.r * smoothstep(0.0, ${jo.toFixed(3)}, behind) * uCastShadowStrength;
  }
  float ref = sc.z - 0.0025;
  vec2 texel = vec2(uCastShadowTexel);
  float shadow = castShadowAt(sc.xy, ref) * 2.0;
  shadow += castShadowAt(sc.xy + texel * vec2(1.5, 0.6), ref);
  shadow += castShadowAt(sc.xy + texel * vec2(-0.6, 1.5), ref);
  shadow += castShadowAt(sc.xy + texel * vec2(-1.5, -0.6), ref);
  shadow += castShadowAt(sc.xy + texel * vec2(0.6, -1.5), ref);
  return shadow / 6.0 * uCastShadowStrength;
}
${So}// Skin with a toenail on it. nail: plate, free edge, the fold of skin around the plate, and the plate's rim.
vec3 withNail(vec3 skin, vec3 light, vec4 nail) {
  vec3 plate = mix(skin, vec3(1.0, 0.90, 0.89) * light, 0.5);
  plate = mix(plate, vec3(1.0, 0.97, 0.95) * light, nail.y * 0.7) * (1.0 - 0.1 * nail.w);
  return mix(skin * mix(vec3(1.0), vec3(0.84, 0.68, 0.68), nail.z), plate, nail.x);
}
float legArcLength(vec3 p) {
  float dy = p.y - 0.105, dz = p.z - 0.075;
  if (dy >= 0.0) return p.y;
  if (dz >= 0.0) return 0.105 - 0.1335 - dz;
  return 0.105 - 0.085 * atan(-dy, -dz);
}
float atlasPattern(vec2 coord, float tile, float cell, float fill) {
  vec2 gx = dFdx(coord) / (cell * fill) * 0.5, gy = dFdy(coord) / (cell * fill) * 0.5;
  vec2 q = coord / cell;
  q.x += 0.5 * floor(q.y);
  vec2 local = (fract(q) - 0.5) / fill + 0.5;
  if (local.x <= 0.0 || local.x >= 1.0 || local.y <= 0.0 || local.y >= 1.0) return 0.0;
  vec2 tileOrigin = vec2(mod(tile, 2.0), floor(tile * 0.5));
  float sdf = textureGrad(uDecalAtlas, (tileOrigin + local) * 0.5, gx, gy).r;
  float blur = max(length(gx), length(gy)) * 2.0;
  return mix(smoothstep(0.47 - blur * 1.5, 0.53 + blur * 1.5, sdf), sdf, clamp(blur * 4.0 - 0.6, 0.0, 1.0));
}
float patternDensity(vec2 coord, float h, out float open, out float accent) {
  open = 0.0;
  accent = 0.0;
  if (uPattern < 0.5) return 1.0;
  if (uPattern < 1.5) {
    vec2 grid = coord / 0.0105;
    grid.x += 0.5 * floor(grid.y);
    vec2 cp = fract(grid) - 0.5;
    float d = length(cp) * 0.0105;
    return 1.0 + 1.8 * (1.0 - aaStep(0.0019, d));
  }
  if (uPattern < 2.5) {
    vec2 grid = vec2(coord.x + coord.y, coord.x - coord.y) / 0.028;
    vec2 cp = (0.5 - abs(fract(grid) - 0.5)) * 0.028 * 0.7071;
    float d = min(cp.x, cp.y);
    return 1.0 + 2.4 * (1.0 - aaStep(0.00055, d));
  }
  if (uPattern < 3.5) {
    vec2 grid = vec2(coord.x + coord.y, coord.x - coord.y) / 0.0125;
    vec2 cp = (0.5 - abs(fract(grid) - 0.5)) * 0.0125 * 0.7071;
    float lineW = 0.00042 + uDenier * 0.0000045;
    float thread = 1.0 - aaStep(lineW, min(cp.x, cp.y));
    thread = max(thread, 1.0 - aaStep(lineW * 1.8, length(cp)));
    open = 1.0 - thread;
    return 1.0;
  }
  if (uPattern < 4.5) {
    float hoop = 1.0 - aaStep(0.25, abs(fract(h / 0.046) - 0.5));
    accent = hoop * uPrint;
    return 1.0 + 2.4 * hoop * (1.0 - uPrint);
  }
  if (uPattern < 5.5) {
    float d = abs(fract(coord.x / 0.0105) - 0.5) * 0.0105;
    return 1.0 + 2.6 * (1.0 - aaStep(0.0009, d));
  }
  if (uPattern < 6.5) {
    // Back seam with a reinforced heel: the seam runs down the back of the leg and under the heel, and the heel
    // patch wraps the heel from the sole up to a point on the Achilles tendon. around is the angle from the seam
    // about the heel's axis (0 at the back, a quarter turn at the sides), carried on forward as a distance.
    float y = vRestPos.y, z = vRestPos.z;
    float d = abs(vRestPos.x - mix(mix(0.003, 0.011, smoothstep(0.0, 0.11, y)), -0.004, smoothstep(0.2, 0.5, y)));
    float around = z < 0.0 ? atan(d, -z) : 1.5708 + z / 0.045;
    float reach = clamp((0.125 - y) / 0.105, 0.0, 1.0);
    float past = around - 1.85 * (0.3 * reach + 0.7 * pow(smoothstep(0.0, 1.0, reach), 1.5));
    float heel = 1.0 - smoothstep(-1.0, 1.0, past / min(fwidth(past) * 0.75, 0.3));
    float behind = max(smoothstep(0.25, 0.6, -normalize(vRestNormal).z), (1.0 - smoothstep(0.07, 0.1, y)) * step(z, 0.0126));
    float seam = (1.0 - aaStep(0.0011, d)) * behind;
    return 1.0 + 5.0 * seam + 2.4 * heel;
  }
  if (uPattern < 7.5) return 1.0 + 3.2 * atlasPattern(coord, 0.0, 0.026, 0.62);
  if (uPattern < 8.5) return 1.0 + 3.2 * atlasPattern(coord, 1.0, 0.026, 0.62);
  if (uPattern < 9.5) {
    vec2 flowerGrid = coord / 0.022;
    flowerGrid.x += 0.5 * floor(flowerGrid.y);
    vec2 fp = (fract(flowerGrid) - 0.5) * 0.022;
    float r = length(fp), ang = atan(fp.y, fp.x);
    float petalR = 0.0062 * (0.62 + 0.38 * abs(cos(2.5 * ang)));
    float petal = 1.0 - aaStep(petalR, r);
    float core = 1.0 - aaStep(0.0015, r);
    float rim = petal * aaStep(petalR - 0.0008, r);
    vec2 hexUv = vec2(coord.x * 0.866 + coord.y * 0.5, coord.y) / 0.0018;
    float diamond = abs(fract(hexUv.x) - 0.5) + abs(fract(hexUv.y) - 0.5);
    float density = 0.16 + 0.34 * aaStep(0.62, diamond);
    density = max(density, petal * 0.8);
    density = mix(density, 0.2, core * 0.9);
    density = max(density, rim);
    return mix(0.35, 3.4, density);
  }
  if (uPattern < 10.5) return mix(3.2, 0.32, smoothstep(0.0, 0.66, h));
  return 1.0 + 3.2 * atlasPattern(coord, 2.0, 0.030, 0.66);
}
float laceCuff(float x, float depth, out float cut) {
  float wave = abs(sin(3.14159 * x / 0.0175));
  float edgeY = 0.0045 * (1.0 - wave);
  cut = 1.0 - aaStep(edgeY, depth);
  vec2 fp = vec2(mod(x, 0.034) - 0.017, depth - 0.027);
  float r = length(fp), ang = atan(fp.y, fp.x);
  float petalR = 0.0088 * (0.62 + 0.38 * abs(cos(2.5 * ang)));
  float petal = 1.0 - aaStep(petalR, r);
  float core = 1.0 - aaStep(0.0021, r);
  float rim = petal * aaStep(petalR - 0.0010, r);
  vec2 leafP = vec2(mod(x + 0.017, 0.034) - 0.017, depth - 0.031);
  float leaf = 1.0 - aaStep(0.0034, length(leafP * vec2(1.0, 2.1)));
  vec2 hexUv = vec2(x * 0.866 + depth * 0.5, depth) / 0.0016;
  float diamond = abs(fract(hexUv.x) - 0.5) + abs(fract(hexUv.y) - 0.5);
  float net = 0.10 + 0.20 * aaStep(0.62, diamond);
  float edgeLine = 1.0 - aaStep(0.0014, abs(depth - edgeY - 0.0011));
  float hemLine = 1.0 - aaStep(0.0021, abs(depth - 0.058));
  float density = net;
  density = max(density, petal * 0.78);
  density = mix(density, 0.12, core * 0.9);
  density = max(density, rim * 1.0);
  density = max(density, leaf * 0.7);
  density = max(density, edgeLine);
  density = max(density, hemLine);
  return mix(12.0, 190.0, density);
}
${Vo}${Ao}void main() {
  ${Ho(`vRestPos`)}
  // The passes for the fading top of the leg (its outside), for its inside alone, and for the solid leg up to
  // the top of the band above the ankle (LOW_PART) and from there up (HIGH_PART): see the depth shader, and
  // addSeenThrough in createStage.
#ifdef FADE_ZONE
  if (!gl_FrontFacing || vFadeHeight <= uFadeStart) discard;
  // Not where the top is seen through the leg's own top (a fold of it behind another part of it).
  if (uMirrorFlipY > 0.0 && seenThroughTop(vWorldPos, uFadeStart)) discard;
#endif
#ifdef LEG_INSIDE
  if (gl_FrontFacing || ${Oo} < 1.0 || vFadeHeight > uFadeStart) discard;
#endif
#ifdef LOW_PART
  if (${Oo} >= 1.0) discard;
#endif
#ifdef HIGH_PART
  // The solid leg alone: whatever else has its depth in place while this is drawn (the curtain) is not drawn.
  if (${Oo} < 1.0 || !gl_FrontFacing || vFadeHeight > uFadeStart) discard;
#endif
  vec3 n = normalize(vNormal);
  if (!gl_FrontFacing) n = -n;
  // Toenails sit on top of the toes. Where the forefoot's skin is drawn under the fabric, it carries them, not
  // the fabric. The lookup is skipped away from the toes; screen-space derivatives stay outside the branches,
  // where they are defined for every pixel.
  bool nearNails = (uUnder > 0.5 || uOverlay < 0.5) && vRestPos.z > 0.15 && vRestPos.y < 0.05 && vRestNormal.y > 0.2;
  vec2 nailAt = vec2(9.0);
  float nailR = 9.0;
  if (nearNails) {
    nailAt = toeNailCoord(vRestPos);
    nailR = pow(dot(pow(abs(nailAt), vec2(3.0)), vec2(1.0)), 1.0 / 3.0);
  }
  // A nail is a plate standing a little above the skin: tilt the normal over its rim.
  float nailHeight = 0.0005 * (1.0 - smoothstep(0.78, 1.0, nailR));
  float nailEdge = fwidth(nailR) * 0.75;
  vec3 dpdx = dFdx(vWorldPos), dpdy = dFdy(vWorldPos);
  vec2 nailSlope = vec2(dFdx(nailHeight), dFdy(nailHeight));
  if (nailR < 1.1) {
    vec3 r1 = cross(dpdy, n), r2 = cross(n, dpdx);
    float det = dot(dpdx, r1);
    n = normalize(abs(det) * n - sign(det) * (nailSlope.x * r1 + nailSlope.y * r2));
  }
  vec3 v = normalize(cameraPosition - vWorldPos);
  float ndv = clamp(dot(n, v), 0.0, 1.0);
  // How far the surface is turned away from the eye around the leg: 0 where it faces the eye as much as the
  // leg can from there, 1 at the leg's outline. The rim light and the fabric's sheen go by this, not by the
  // angle to the line of sight (1 - ndv): looking down or up along the leg, all of its surface is seen at a
  // glancing angle, and what belongs to its outline would spread over the whole leg.
  vec3 fiber = normalize(vTangent - n * dot(n, vTangent));
  float alongView = dot(fiber, v);
  float outline = 1.0 - clamp(ndv / max(sqrt(max(1.0 - alongView * alongView, 0.0)), 0.05), 0.0, 1.0);
  float ndl = dot(n, uKeyDir);
  float height = vRestPos.y;
#ifdef LEG_INSIDE
  // All but invisible: the other leg's shadow would not tell on it.
  float lit = 1.0;
#else
  float lit = 1.0 - castShadow(min(uRoomLight.r, min(uRoomLight.g, uRoomLight.b)) < 0.999);
#endif
  float hardLit = smoothstep(-0.04, 0.10, ndl) * lit;
  float fabLit = smoothstep(-0.28, 0.34, ndl) * lit;
  vec3 roomLit = roomLight(ndl, lit);
  vec3 hemi = mix(uFillBottom, uFillTop, n.y * uMirrorFlipY * 0.5 + 0.5) * roomLit;
  float rim = smoothstep(0.62, 0.86, outline) * smoothstep(0.0, 0.35, dot(n, uRimDir));
  float skinLit = mix(smoothstep(-0.34, 0.46, ndl) * lit, hardLit, 0.3);
  vec3 bareSkin = mix(uSkinShade, uSkinLit, skinLit);
  float terminator = smoothstep(-0.30, -0.02, ndl) * (1.0 - smoothstep(-0.02, 0.26, ndl));
  bareSkin = mix(bareSkin, uSkinScatter, terminator * 0.2);
  bareSkin *= hemi;
  float underLit = smoothstep(-0.30, 0.42, ndl) * lit;
  vec3 underSkin = mix(uSkinShade, uSkinLit, underLit);
  underSkin = mix(underSkin, uSkinScatter, (1.0 - abs(underLit * 2.0 - 1.0)) * 0.16);
  underSkin *= hemi;
  float bulge = smoothstep(0.05, 0.95, vSkinFx.x), hollow = smoothstep(0.05, 0.95, -vSkinFx.x);
  float bumpShade = 1.0 - 0.05 * bulge + 0.03 * hollow;
  vec3 skinTint = mix(vec3(1.0), vec3(1.0, 0.86, 0.85), vSkinFx.y * 0.75) * mix(vec3(1.0), vec3(0.985, 0.945, 0.94), bulge) * (1.0 + 0.03 * hollow);
  float restNy = normalize(vRestNormal).y;
  // The parts of the sole that rest on the floor are flushed; the arch and the creases under the toes stay pale.
  float sole = smoothstep(0.1, 0.55, -restNy) * (1.0 - smoothstep(0.03, 0.05, height));
  float contact = sole * (1.0 - smoothstep(0.0035, 0.0115, height));
  skinTint *= mix(vec3(1.0), vec3(1.0, 0.82, 0.80), contact) * mix(vec3(1.0), vec3(1.05, 1.03, 0.99), sole - contact);
  // Veins show faintly through the skin, where it is bare or behind fabric sheer enough to tell.
  if (uIsSkin > 0.5 || height > uCuffY || uUnder > 0.5 || uDenier < 30.0) skinTint *= mix(vec3(1.0), vec3(0.90, 0.95, 0.985), skinVeins(vRestPos, normalize(vRestNormal)) * 0.4);
  // The sides of the toes sink into the shade between them.
  float betweenToes = vBetweenToes;
  bareSkin *= skinTint * mix(vec3(1.0), vec3(0.80, 0.62, 0.62), betweenToes);
  underSkin *= skinTint;
  if (nailR < 1.5) {
    vec4 nail = vec4(1.0 - smoothstep(1.0 - nailEdge, 1.0 + nailEdge, nailR), smoothstep(0.8 - nailEdge, 0.8 + nailEdge, nailR) * smoothstep(0.1, 0.5, nailAt.y), 0.0, smoothstep(0.7, 1.0, nailR));
    nail.z = (1.0 - smoothstep(1.13 - nailEdge, 1.13 + nailEdge, nailR)) * mix(1.0, 0.55, smoothstep(0.2, 0.7, nailAt.y));
    vec3 nailGloss = vec3(0.3) * nail.x * smoothstep(0.45, 0.75, pow(max(dot(n, normalize(uKeyDir + v)), 0.0), 18.0));
    bareSkin = withNail(bareSkin, hemi * mix(0.86, 1.06, skinLit), nail) + nailGloss;
    underSkin = withNail(underSkin, hemi * mix(0.86, 1.06, underLit), nail) + nailGloss;
  }
  vec3 wet = vUv.x >= 0.0 ? texture2D(uWetMap, vec2(vUv.x * uWetMapSlot.x + uWetMapSlot.y, vUv.y)).rgb : vec3(0.0);
  float soak = wet.r;
  float wetness = smoothstep(0.075, 0.15, soak) * clamp(0.5 + soak * 0.7, 0.0, 1.0);
  float film = smoothstep(0.04, 0.35, wet.g);
  float fresh = wet.b;
  vec3 underSeen = vec3(0.0);
  if (uUnder > 0.5) {
    // Skin under a stocking: only what the fabric's own pass lets show through, tinted by the dye.
    vec3 underDye = mix(uDye, uWetDye.rgb, uWetDye.a * wetness);
    vec3 underTint = mix(mix(vec3(1.0), underDye / max(max(underDye.r, underDye.g), max(underDye.b, 0.02)), uThrough), vec3(1.0), wetness * 0.6);
    underSeen = underSkin * mix(vec3(1.0), vec3(0.97, 0.86, 0.86), wetness) * mix(vec3(1.0), vec3(0.50, 0.42, 0.48), betweenToes * 0.85) * underTint;
    // Right under the nearest fabric that is all: the fabric's own pass covers it. Skin that is seen through
    // another part of the fabric (between two toes, say) goes on to wear the fabric that lies on it (vCover).
    if (uCover < 0.5) {
      gl_FragColor = vec4(underSeen, uOpacity * exp(-max(vWorldPos.y * uMirrorFlipY, 0.0) * uMirrorFalloff));
      return;
    }
  }
  float cuffDy = height - uCuffY;
  float fabric = (1.0 - uIsSkin) * mix(1.0, vCover, uUnder);
  // The cuff's own density and how much of it there is here: it goes over into the stocking's across its lower
  // edge, from the one density to the other (never through a thinner fabric than either).
  float cuffDen = 0.0, cuffAmt = 0.0, cut = 0.0;
  float stripe = 0.0, rib = 0.0, bandEdge = 0.0;
  if (uHasCuff > 0.5 && fabric > 0.5 && cuffDy > -0.075) {
    float depth = -cuffDy;
    if (uCuffStyle > 0.5 && uCuffStyle < 1.5) {
      // The lace is drawn for the band of a thigh-high. A shorter stocking has a narrower band, and its lace is
      // that much smaller all over: as deep as its band is to the thigh-high's.
      float lace = uBand / ${Mo.toFixed(3)};
      cuffDen = laceCuff(vUv.x / lace, depth / lace, cut);
      cuffAmt = 1.0 - aaStep(0.0605, depth / lace);
    } else {
      cut = 1.0 - aaStep(0.0, depth);
      float pastBand = aaStep(uBand, depth);
      cuffDen = uDenier * 2.6 + 25.0;
      cuffAmt = 1.0 - pastBand;
      bandEdge = (1.0 - aaStep(0.0009, abs(depth - uBand))) * uPrint;
      if (uCuffStyle > 1.5 && uCuffStyle < 2.5)
      stripe = (aaStep(0.007, depth) - aaStep(0.0125, depth) + aaStep(0.018, depth) - aaStep(0.0235, depth)) * (1.0 - pastBand);
      if (uCuffStyle > 2.5)
      rib = (1.0 - pastBand) * (1.0 - cut);
    }
    fabric *= 1.0 - cut;
    bareSkin *= mix(vec3(1.0), vec3(0.90, 0.80, 0.80), cut * exp(-max(cuffDy, 0.0) / 0.0045) * 0.75);
  }
  // A material that is all shine (latex) takes no water in. What another fabric on this leg soaked up before
  // stays in the wet map, for when that fabric is back, but shows on the skin only: latex has no wet patch.
  float allShine = smoothstep(0.5, 1.0, uMatWet.z) * fabric;
  wetness *= 1.0 - allShine;
  float open, accent;
  float patMul = patternDensity(vUv * vec2(uMirror, 1.0), legArcLength(vRestPos), open, accent);
  bool isNet = uPattern > 2.5 && uPattern < 3.5;
  accent = max(max(accent, clamp((patMul - 1.0) * 0.5, 0.0, 1.0) * uPrint), stripe);
  float denier = uDenier * pow(max(vStretch, 0.3), -0.65) * patMul;
  if (isNet) denier = mix(uDenier * 4.0, 0.0, open);
  denier = mix(denier, cuffDen, cuffAmt);
  // Reinforced toe: a denser knit over the toes, closed by a seam across their tops. Hosiery has one; fabrics
  // too thick to see through do not.
  float toeKnit = uToe * (isNet ? 0.0 : clamp(uMatKnit.x * 5.0, 0.0, 1.0)) * step(height, 0.07) * (1.0 - smoothstep(130.0, 220.0, uDenier));
  float capEdge = toeCap(vRestPos), seamAt = toeSeam(vRestPos);
  float seam = (1.0 - aaStep(0.0007, abs(seamAt))) * smoothstep(-0.35, 0.1, restNy) * (0.85 + 0.15 * sin(vRestPos.x * 7800.0)) * toeKnit;
  denier *= 1.0 + toeKnit * (0.6 * smoothstep(-0.0012, 0.0012, capEdge) + 0.4 * (1.0 - aaStep(0.0007, abs(capEdge)))) + 1.3 * seam;
  // The sole is stretched thin where it bears weight and hangs slack under the arch.
  denier *= 1.0 + 0.2 * sole - 0.42 * contact;
  vec3 dye = mix(uDye, uDye2, accent);
  dye = mix(dye, uWetDye.rgb, uWetDye.a * wetness);
  // How much light the yarn throws back, and how light it is to the eye.
  float yarnAlbedo = dot(dye, vec3(0.2126, 0.7152, 0.0722)), yarnLight = sqrt(yarnAlbedo);
  // Ribs: the knit is thin between them, and the skin shows there. Dark yarn lets it show between its stitches
  // alone. Light yarn lets light through itself as well (RIB_THROUGH for white yarn, at the middle between two
  // ribs), however little the knit is stretched.
  float ribAmt = max(rib, uMatKnit.y * fabric), ribShade = 1.0, yarnThrough = 0.0;
  if (ribAmt > 0.001) {
    float ribWave = 0.5 + 0.5 * sin(vUv.x * 6.2832 / 0.0042);
    ribShade = mix(1.0, 0.82 + 0.3 * ribWave, ribAmt);
    denier *= mix(1.0, 0.7 + 0.6 * ribWave, ribAmt);
    yarnThrough = ${No.toFixed(2)} * yarnAlbedo * ribAmt * (1.0 - ribWave) * (1.0 - ribWave);
  }
  denier *= 1.0 - uMatWet.x * wetness;
  float trans0 = exp(-denier / 50.0);
  trans0 += (1.0 - trans0) * yarnThrough;
  float transView = pow(trans0, 1.0 / max(ndv, 0.035));
  float grazing = 1.0 - ndv;
  float transSoft = trans0 * (1.0 - smoothstep(0.30, 0.97, pow(grazing, 0.85)));
  float sheer = mix(transView, transSoft, 0.6);
  float knit = texture2D(uKnitTex, vUv * vec2(1150.0, 1500.0) * uMatKnit.w).r;
  float knitAmt = (isNet ? 0.0 : uMatKnit.x) * (1.0 - 0.75 * wetness);
  sheer = clamp(sheer * (1.0 + knitAmt * (0.5 - knit) * 1.6), 0.0, 1.0);
  vec3 dyeDark = dye * (1.0 - uMatWet.y * wetness * (1.0 - 0.8 * uWetDye.a));
  // Fuzzy fabrics (cotton, velvet) scatter light off their fibers: their sheen and the rim lights on them are
  // softer and broken up by the fibers' grain, the knit and the ribs, where a smooth yarn gives a clean highlight.
  float fuzz = (1.0 - smoothstep(0.1, 0.25, uGloss)) * fabric, fuzzShade = 1.0;
  // The ribs shade the fabric between them, and so do the stitches of a fuzzy fabric's thick yarn, by how light
  // it is (STITCH_SHADE: dark yarn shows its stitches in its sheen alone, below). A light fabric lights its
  // own folds again with the light it throws back, so they shade it less.
  float folds = ribShade * mix(1.0, knit / uKnitMean, ${Po.toFixed(2)} * yarnLight * knitAmt * fuzz);
  vec3 foldLit = folds / (1.0 - dyeDark * (1.0 - folds));
  vec3 fabCol = dyeDark * mix(uShade, vec3(1.0), fabLit) * hemi * mix(1.0, bumpShade, 0.6) * foldLit * (1.0 - 0.2 * bandEdge) * (1.0 - 0.15 * seam);
  float grainSize = max(fwidth(vUv.x), fwidth(vUv.y)) * 4200.0;
  if (uGloss < 0.25) {
    float grain = 1.0 + clamp(1.3 - grainSize, 0.0, 1.0) * (0.55 * valueNoise(vUv * 4200.0) + 0.3 * valueNoise(vUv * vec2(9500.0, 2100.0)));
    fuzzShade = mix(1.0, grain * ribShade * mix(1.0, knit / uKnitMean, 0.6), fuzz);
  }
  fabCol += uSheenColor * pow(outline, uMatKnit.z) * uSheenAmount * (1.0 - wetness) * mix(0.45, 1.0, fabLit) * roomLit * mix(1.0, 0.6, fuzz) * fuzzShade;
  fabCol += (0.5 + 0.5 * cos(6.2832 * (ndv * 0.75 + vec3(0.05, 0.38, 0.70)))) * vec3(0.040, 0.030, 0.045) * uMatWet.w * mix(0.5, 1.0, fabLit) * roomLit;
  vec3 dyeHue = dye / max(max(dye.r, dye.g), max(dye.b, 0.02));
  vec3 throughTint = mix(vec3(1.0), dyeHue, uThrough);
  if (uSecret.a > 0.5) {
    float secret = atlasPattern(vUv * vec2(uMirror, 1.0), uSecret.a - 1.0, 0.034, 0.72) * smoothstep(0.09, 0.26, max(soak * (1.0 - allShine), wet.g * 0.6));
    fabCol = mix(fabCol, uSecret.rgb * mix(vec3(0.72, 0.66, 0.76), vec3(1.0), fabLit) * hemi, secret * 0.92);
    sheer *= 1.0 - 0.9 * secret;
  }
  vec3 seenSkin = underSkin * mix(vec3(1.0), vec3(0.97, 0.86, 0.86), wetness);
  seenSkin *= mix(vec3(1.0), vec3(0.50, 0.42, 0.48), betweenToes * 0.85);
  throughTint = mix(throughTint, vec3(1.0), wetness * 0.6);
  // Over the forefoot the skin is a surface of its own under the fabric (drawn first, with uUnder), and shows
  // through the fabric itself: "through" is how much of what lies behind this fragment stays visible.
  // Only fabric sheer enough to tell: a nearly opaque one paints what little shows itself, like the rest of the leg.
  float overlay = uOverlay * (1.0 - uUnder) * smoothstep(0.114, 0.128, vRestPos.z) * (1.0 - smoothstep(0.075, 0.09, height)) * smoothstep(0.004, 0.03, sheer);
  float through = sheer * overlay * fabric;
  vec3 stockCol = fabCol * (1.0 - sheer) + seenSkin * throughTint * sheer * (1.0 - overlay);
  vec3 col = mix(mix(bareSkin * mix(vec3(1.0), vec3(0.94, 0.88, 0.88), wetness), underSeen, uUnder), stockCol, fabric);
#ifdef LEG_INSIDE
  // The inside of the leg, from the ankle up: all but invisible, and gone by where the top begins to fade. Its
  // color as it is so far will do: no straps, no sheen, no rim light, nothing that shines. It comes in as the
  // eye begins to look down into the leg (see lookInto in createStage).
  float insideFade = mix(0.92, 1.0, smoothstep(uFadeStart - 0.10, uFadeStart, vFadeHeight));
  gl_FragColor = vec4(col / max(1.0 - through, 0.001), (1.0 - insideFade) * uOpacity * uInto * (1.0 - through));
  return;
#endif
  if (uGarter > 0.5 && uIsSkin < 0.5 && cuffDy > -0.014) {
    vec2 gp = vRestPos.xz - vec2(-0.004, 0.034);
    float gr = length(gp), gAng = atan(gp.x, gp.y);
    float strapD = min(abs(gAng - 0.28), abs(gAng - 1.72)) * gr;
    float strap = (1.0 - aaStep(0.0072, strapD)) * aaStep(0.004, cuffDy);
    float clip = (1.0 - aaStep(0.0098, strapD)) * aaStep(-0.011, cuffDy) * (1.0 - aaStep(0.006, cuffDy));
    vec3 strapCol = (uDye * 0.92 + 0.02) * mix(uShade, vec3(1.0), fabLit) * hemi;
    strapCol += uSheenColor * 0.16 * (1.0 - smoothstep(0.0, 0.0072, strapD)) * mix(0.4, 1.0, fabLit) * roomLit;
    strapCol *= 1.0 - 0.25 * smoothstep(0.0052, 0.0072, strapD);
    vec3 clipCol = vec3(0.80, 0.80, 0.86) * mix(0.55, 1.15, fabLit) * hemi + vec3(0.5) * pow(max(dot(n, normalize(uKeyDir + v)), 0.0), 30.0) * lit;
    col *= 1.0 - 0.14 * (1.0 - smoothstep(0.0072, 0.0115, strapD)) * aaStep(0.004, cuffDy) * (1.0 - strap);
    col = mix(col, strapCol, strap);
    col = mix(col, clipCol, clip);
  }
  vec3 h = normalize(uKeyDir + v);
  float tdh = dot(fiber, h);
  float aniso = pow(sqrt(max(0.0, 1.0 - tdh * tdh)), 55.0) * smoothstep(-0.15, 0.35, ndl) * lit;
  float side = smoothstep(0.86, 0.97, sqrt(max(0.0, 1.0 - restNy * restNy))) * smoothstep(0.07, 0.14, height);
  vec3 hPerp = h - fiber * tdh;
  float hdn = max(dot(n, hPerp) / max(length(hPerp), 1e-4), 0.0);
  // The long highlight along the fibers belongs to the leg, where they run straight: a streak where the surface
  // faces the light (half as strong 15 degrees to either side), with a little of it for the rest of the lit
  // side (uHighlightFalloff). Broader than that, a leg seen at the angle that mirrors the lamp washes out.
  // Where a pose bends the fibers it is kept tighter still, and on the foot and around the ankle, where they
  // turn, it fades out: there it only ever showed as stray streaks, and the round highlights are enough.
  float onLeg = smoothstep(0.10, 0.18, height);
  float lobe = mix(mix(1.0, pow(hdn, 20.0), uHighlightFalloff), pow(hdn, 30.0) * 0.6, max(smoothstep(0.004, 0.05, vTangentShift), 1.0 - onLeg));
  float knitMod = mix(1.0, knit / uKnitMean, isNet ? 0.0 : uMatKnit.x);
  float sheenStripe = (smoothstep(0.42, 0.78, aniso) * 0.7 + aniso * 0.3) * side * lobe * knitMod;
  col += uKeyColor * sheenStripe * uStripe * uGloss * 0.55 * fabric * (1.0 - 0.35 * sheer);
  float rimShade = (1.0 - betweenToes) * mix(1.0, 0.3, fuzz) * fuzzShade;
  col += uRimColor * rim * mix(0.55, 0.30, fabric) * rimShade;
  col += uRim2Color * smoothstep(0.55, 0.86, outline) * smoothstep(-0.1, 0.4, dot(n, uRim2Dir)) * mix(0.55, 0.34, fabric) * rimShade;
  if (uCaustic > 0.0) col *= 1.0 + uCaustic * (caustics(vWorldPos.xz * 2.6 + vWorldPos.y * uMirrorFlipY * vec2(1.1, 0.6), uTime * 0.8) - 0.2) * smoothstep(0.85, 0.05, vWorldPos.y * uMirrorFlipY) * smoothstep(-0.2, 0.3, ndl);
  float ndh = max(dot(n, h), 0.0);
  // What shines: water on the surface, and a shiny material itself (latex). Water is a smooth film: it mirrors
  // its surroundings in full and takes the lamps' highlights at full strength. The material is finely rough:
  // it mirrors the room less (SHINE_ENV), most of all at a glancing angle, where a mirror would turn all white,
  // and its highlights from the lamps are dimmer (SHINE_KEY).
  // Water only makes a film on a smooth surface. A fuzzy fabric takes it into its pile and stays rough: wet, it
  // is darker, shines only a little of what a film does (FUZZ_WET_SHINE), and that as a soft glow where it faces
  // the lamp: no mirror-sharp highlights, no streak along the leg, no glitter, no bright line around the wet patch.
  float waterGloss = mix(1.0, ${wo.toFixed(2)}, fuzz);
  // A material that is all shine mirrors as it is, and water on it adds nothing to that: no brighter patch where
  // the film lies, no white flash where water has just hit. Those are for nylon, glossy or not, and for skin.
  float shineSpec = uMatWet.z * fabric;
  float waterSpec = max(max(film, wetness * 0.55), fresh * 0.8);
  waterSpec = mix(waterSpec, min(waterSpec, 1.0), fuzz) * waterGloss * (1.0 - allShine);
  float specAmt = max(waterSpec, shineSpec), envAmt = max(waterSpec, shineSpec * ${Co.toFixed(2)});
  float keyAmt = max(waterSpec, shineSpec * ${To.toFixed(2)});
  float wetEdge = smoothstep(0.06, 0.085, soak) * (1.0 - smoothstep(0.085, 0.2, soak));
  float wetRing = smoothstep(0.13, 0.17, soak) * (1.0 - smoothstep(0.17, 0.26, soak));
  float edgeAmt = mix(0.3, 1.0, fabric) * (1.0 - allShine);
  wetEdge *= edgeAmt;
  // The bright line around a wet patch is light caught by the edge of the water on a smooth yarn (nylon). A
  // fuzzy fabric has none: its wet patch is only darker. (Latex has no wet patch at all.)
  wetRing *= edgeAmt * (1.0 - fuzz);
  col *= 1.0 - wetEdge * 0.38;
  // The lamp's highlights are the lamp's own mirror image: where the other leg stands in its way there are none
  // (lit), and they go out as softly as that leg's shadow comes on. What a wet or shiny surface mirrors of the
  // room is not the lamp's, and stays.
  float anisoTight = pow(sqrt(max(0.0, 1.0 - tdh * tdh)), 260.0);
  float glint = smoothstep(0.25, 0.6, anisoTight) * smoothstep(-0.2, 0.3, ndl) * lobe * lit * onLeg * (1.0 - fuzz);
  if (specAmt > 0.0) {
    float spec = mix(smoothstep(0.962, 0.982, ndh) * 1.4 + pow(ndh, 140.0) * 0.6 + pow(ndh, 22.0) * 0.22, pow(ndh, 22.0), fuzz);
    float fres = 0.02 + 0.98 * pow(1.0 - ndv, 5.0);
    vec3 refl = reflect(-v, n);
    vec3 env = mix(uEnvLo, uEnvHi, smoothstep(-0.05, 0.6, refl.y * uMirrorFlipY));
    env += uEnvAColor * pow(max(dot(refl, uEnvADir), 0.0), 5.0) + uEnvBColor * pow(max(dot(refl, uEnvBDir), 0.0), 5.0);
    col += uKeyColor * (spec * lit + glint * 1.15) * keyAmt + env * fres * 0.9 * envAmt;
  }
  col += uKeyColor * wetRing * 0.22 * smoothstep(-0.3, 0.4, ndl) * lit;
  float pearl = uMatWet.w * fabric;
  vec2 gridUv = vUv * 260.0;
  float fw = max(fwidth(gridUv.x), fwidth(gridUv.y));
  float sparkAmt = max(max(film, wetness * 0.22) * waterGloss, pearl * 0.8);
  if (sparkAmt > 0.2) {
    vec2 cell = floor(gridUv);
    vec2 rnd = fract(sin(vec2(dot(cell, vec2(127.1, 311.7)), dot(cell, vec2(269.5, 183.3)))) * 43758.5453);
    float sparkR = max(0.07, fw * 0.9);
    float d = length(fract(gridUv) - 0.5 - (rnd - 0.5) * 0.6);
    float twinkle = smoothstep(0.55, 0.95, sin(dot(v, vec3(rnd * 37.0, 11.0)) * 3.0 + rnd.y * 6.28));
    float spark = (1.0 - smoothstep(sparkR * 0.5, sparkR, d)) * twinkle * step(0.78 - 0.3 * pearl, rnd.x) * smoothstep(0.2, 0.6, sparkAmt);
    col += mix(vec3(1.05), 0.75 + 0.5 * cos(6.2832 * (rnd.y + vec3(0.0, 0.33, 0.67))), pearl * 0.7) * spark * smoothstep(-0.4, 0.3, ndl) * lit;
  }
  // Skin under a stocking that wears no fabric itself looks exactly as it does right under the fabric.
  if (uUnder > 0.5) col = mix(underSeen, col, vCover);
  float fade = smoothstep(uFadeStart, uFadeEnd, vFadeHeight);
  // Seen through the leg itself, from the ankle up: the inside all but invisible (and gone by where the top
  // begins to fade), the outside not at all (what of it is past the band above the ankle has no depth, and is
  // not drawn in the first place). See the depth shader.
  float ankleFade = ${Oo};
  if (!gl_FrontFacing) fade = max(fade, ankleFade * mix(0.92, 1.0, smoothstep(uFadeStart - 0.10, uFadeStart, vFadeHeight)));
  else if (ankleFade > 0.0 && uMirrorFlipY > 0.0 && seenThroughTop(vWorldPos, uFadeStart)) fade = max(fade, ankleFade);
  float alpha = (1.0 - fade) * uOpacity * exp(-max(vWorldPos.y * uMirrorFlipY, 0.0) * uMirrorFalloff);
  gl_FragColor = vec4(col / max(1.0 - through, 0.001), alpha * (1.0 - through));
}
`,qo=e=>1-(1-e)**3,Jo=.55,Yo=.32,Xo=[[0,.8,.03],[0,.62,.03],[0,.49,.02],[0,.33,0],[0,.17,0],[.005,.07,.01],[0,.03,.11]],Zo=[.14,.14,.09,.085,.095,.115,.115],Qo=1,$o=2;function es(e,t){let n=(e,t)=>{let n=new Float32Array(e.length+t.length);return n.set(e),n.set(t,e.length),n},r=e.pos.length/3,i=new Uint32Array(e.idx.length+t.idx.length);return i.set(e.idx),t.idx.forEach((t,n)=>{i[e.idx.length+n]=t+r}),{pos:n(e.pos,t.pos),nrm:n(e.nrm,t.nrm),uv:n(e.uv,t.uv),idx:i}}var ts=class{constructor(e,t,n=null){let r=this.rest=n?es(e,n):e;this.look=t;let i=this.n=r.pos.length/3,a=r.idx.length/3,o=this.stockingVerts=e.pos.length/3,s=e.idx.length/3;this.floorY=1/0;for(let t=1;t<e.pos.length;t+=3)this.floorY=Math.min(this.floorY,r.pos[t]);this.foot=[];for(let e=0;e<o;e++)r.pos[e*3+1]<.14&&this.foot.push(e);this.triGroup=new Uint8Array(a);let c=null;if(n){let e=c=new Int32Array(a*2).fill(-1),t=e=>r.pos[e*3+2]>Ta.cut&&r.pos[e*3+1]<Ta.maxY;for(let e=0;e<s;e++)t(r.idx[e*3])&&t(r.idx[e*3+1])&&t(r.idx[e*3+2])&&(this.triGroup[e]=Qo);this.triGroup.fill($o,s),n.uvTri.forEach((t,n)=>{t>=0&&(e[s+n]=t,e[a+s+n]=a+t)})}this.bare=[!1,!1],this.poses={};for(let[e,t]of Object.entries(Be))this.poses[e]={...t,legs:_o(t.legs.map(e=>({...e})),r.pos,this.foot,this.floorY)};let l=new Float32Array(i*6),u=new Float32Array(i*6),d=new Float32Array(i*4),f=new Float32Array(i*2),p=new Float32Array(i*2),m=new Uint32Array(a*6);for(let e=0;e<i;e++)d[e*2]=r.uv[e*2]*.5,d[e*2+1]=r.uv[e*2+1],d[(i+e)*2]=r.uv[e*2]*.5+.5,d[(i+e)*2+1]=r.uv[e*2+1],f[e]=f[i+e]=Lo(r.pos[e*3],r.pos[e*3+1],r.pos[e*3+2]),p[e]=p[i+e]=r.pos[e*3+1];m.set(r.idx);for(let e=0;e<r.idx.length;e++)m[r.idx.length+e]=r.idx[e]+i;this.pos=l,this.nrm=u,this.legTris=a,this.name=He;let h=this.poses[this.name];this.spec=h.legs.map(e=>({...e})),this.from=this.spec.map(e=>({...e})),this.to=this.spec.map(e=>({...e})),this.t=1,this.solo=!!h.solo,this.shown=[1,+!this.solo],this.presence=[...this.shown],this.away=[0,0],this.awayNow=[0,0],this.legs=[0,1].map(()=>({p:null,lift:0,m:new Float64Array(16),axis:Xo.map(()=>[0,0,0])})),this.footprint={x:0,z:.04,w:.3,d:.3},this.front=.21,this.moving=!1,this._settled=[null,null],this._place(),this._collide(this.spec),this.surface=new ga({pos:l,nrm:u,uv:d,idx:m,ry:f,height:p,legTris:a,islandOf:c}),this._skipTris(0),this._skipTris(1),this._index()}_skipTris(e){let t=this.surface.skip,n=this.triGroup,r=this.bare[e]?Qo:$o;for(let i=0,a=e*this.legTris;i<n.length;i++)t[a+i]=+(n[i]===r)}_index(){this.surface.rebuild(this.solo?this.legTris:this.legTris*2)}setBare(e,t){return this.bare[e]!==t&&(this.bare[e]=t,this.n>this.stockingVerts&&(this._skipTris(e),this._index(),!0))}_place(){for(let e=0;e<2;e++){let t=this.legs[e],n=t.p=no(this.spec[e]),r=e===0?1:-1;t.lift=mo(this.rest.pos,this.foot,n,this.floorY),po(n,r,t.lift,t.m),this.look.setLegPose(e,n,t.m),Xo.forEach((e,i)=>go(n,r,t.lift,e[0],e[1],e[2],t.axis[i]))}this.look.setCastPoints(this.legs[0].axis.concat(this.legs[1].axis),Zo.concat(Zo)),this.applyOpacity()}applyOpacity(e=!1){for(let t=0;t<2;t++){let n=e?0:this.awayNow[t];this.look.setLegOpacity(t,this.presence[t]*(1-.84*n))}}_collide(e){let t=this.pos,n=this.n,r=this.stockingVerts,i=this.solo,a=1/0,o=-1/0,s=1/0,c=-1/0;for(let l=0;l<2;l++){let u=no(e[l]),d=mo(this.rest.pos,this.foot,u,this.floorY);if(ho(this.rest.pos,this.rest.nrm,u,l===0?1:-1,d,t,this.nrm,l*n),l!==1||!i)for(let e=l*n,i=e+r;e<i;e++){let n=t[e*3],r=t[e*3+2];n<a&&(a=n),n>o&&(o=n),r<s&&(s=r),r>c&&(c=r)}}this.front=c;let l=this.footprint;i?(l.x=0,l.z=.04,l.w=.3,l.d=.3):(l.x=(a+o)/2,l.z=(s+c)/2,l.w=Math.max(.3,o-a+.1),l.d=Math.max(.3,c-s+.06))}setPose(e,{instant:t=!1}={}){let n=this.poses[e];if(!n||e===this.name)return!1;let r=this.solo;return this.name=e,this.solo=!!n.solo,this.from=this.spec.map(e=>({...e})),this.to=n.legs.map(e=>({...e})),r&&!this.solo&&(this.from[1]={...this.to[1]},this.spec[1]={...this.to[1]}),this.solo&&(this.to[1]={...this.spec[1]}),this.shown=[1,+!this.solo],this.t=+!!t,t&&(this.spec=this.to.map(e=>({...e})),this.presence=[...this.shown],this.awayNow=[...this.away],this._place()),this._collide(this.to),this._index(),this.moving=!t,!0}setAway(e,t){this.away[e]=t}get awayLeg(){return this.awayNow[0]>.5?0:this.awayNow[1]>.5?1:-1}update(e){let t=!1,n=!1;if(this.t<1){this.t=Math.min(1,this.t+e/Jo);let n=qo(this.t);for(let e=0;e<2;e++)eo(this.from[e],this.to[e],n,this.spec[e]);t=!0}let r=(t,n,r)=>{let i=n-t,a=e/r;return Math.abs(i)<=a?n:t+Math.sign(i)*a};for(let e=0;e<2;e++)this.presence[e]!==this.shown[e]&&(this.presence[e]=r(this.presence[e],this.shown[e],Yo),t=!0),this.awayNow[e]!==this.away[e]&&(this.awayNow[e]=r(this.awayNow[e],this.away[e],.28),n=!0);t?this._place():n&&this.applyOpacity();let i=this.moving&&!t;return this.moving=t,t?`moving`:i?`settled`:n?`fading`:null}point(e,t,n,r,i=[0,0,0]){let a=this._settled[e];if(!a||a.spec!==this.to[e]){let t=no(this.to[e]);a=this._settled[e]={spec:this.to[e],p:t,lift:mo(this.rest.pos,this.foot,t,this.floorY)}}return go(a.p,e===0?1:-1,a.lift,t,n,r,i)}distanceToLeg(e,t,n,r){let i=this.legs[e].axis,a=1/0;for(let e=0;e+1<i.length;e++){let o=i[e],s=i[e+1],c=s[0]-o[0],l=s[1]-o[1],u=s[2]-o[2],d=Math.min(1,Math.max(0,((t-o[0])*c+(n-o[1])*l+(r-o[2])*u)/(c*c+l*l+u*u)));a=Math.min(a,Math.hypot(t-o[0]-c*d,n-o[1]-l*d,r-o[2]-u*d))}return a}get visibleLegs(){return this.solo?[0]:[0,1]}},ns=`
${Cn}${Uo}uniform mat4 uBowMatrix;
varying vec3 vWorldPos, vNormal, vLocalPos;
varying float vFadeHeight;
void main() {
  vec3 local = (uBowMatrix * vec4(position, 1.0)).xyz;
  mat3 jac;
  vec3 p = skinPosition(local, jac);
  // The bow lies on the fabric, so it goes in and out with it where the cuff presses the leg (see pressCuff):
  // each part by as much as the fabric at its height, along the bow's own axis.
  p += skinNormal(jac, normalize(uBowMatrix[2].xyz)) * cuffProfile(local.y - uCuffY);
  vec4 world = modelMatrix * vec4(p, 1.0);
  vWorldPos = world.xyz;
  vNormal = normalize(mat3(modelMatrix) * skinNormal(jac, mat3(uBowMatrix) * normal));
  vLocalPos = position;
  vFadeHeight = local.y - 0.3346 * (local.x - 0.066) + 0.0157 * (local.z - 0.04);
  gl_Position = projectionMatrix * viewMatrix * world;
}
`,rs=`
uniform vec3 uKeyDir, uKeyColor, uFillTop, uFillBottom, uBowColor, uBowShade;
uniform float uFadeStart, uFadeEnd, uOpacity;
varying vec3 vWorldPos, vNormal, vLocalPos;
varying float vFadeHeight;
${Ao}void main() {
  vec3 n = normalize(vNormal);
  if (!gl_FrontFacing) n = -n;
  vec3 v = normalize(cameraPosition - vWorldPos);
  float ndv = clamp(dot(n, v), 0.0, 1.0);
  float lit = smoothstep(-0.1, 0.25, dot(n, uKeyDir));
  // What the lamp does not reach is lit by the room alone.
  vec3 hemi = mix(uFillBottom, uFillTop, n.y * 0.5 + 0.5) * roomLight(dot(n, uKeyDir), 1.0);
  vec3 col = uBowColor * mix(uBowShade, vec3(1.0), lit) * hemi;
  col += uKeyColor * 0.26 * pow(max(dot(n, normalize(uKeyDir + v)), 0.0), 18.0);
  col *= 0.80 + 0.20 * smoothstep(0.0, 0.008, abs(vLocalPos.x));
  col *= mix(0.60, 1.0, smoothstep(0.05, 0.32, ndv));
  gl_FragColor = vec4(col, (1.0 - smoothstep(uFadeStart, uFadeEnd, vFadeHeight)) * uOpacity);
}
`,is=`
varying vec3 vWorldPos;
void main() {
  vec4 world = modelMatrix * vec4(position, 1.0);
  vWorldPos = world.xyz;
  gl_Position = projectionMatrix * viewMatrix * world;
}
`,as=`
${yo}uniform sampler2D uFloorShadow, uContactShadow, uPuddleTex, uLogoTex;
uniform vec4 uShadowRect, uContactRect, uPuddleRect, uLogoRect;
uniform vec3 uFloorColor, uShadowColor;
uniform vec2 uSpotCenter;
uniform vec4 uRipples[16];
uniform float uTime, uFloorFade;
varying vec3 vWorldPos;
#if SCENE == 0
void main() {
  vec3 bg = studioGradient(gl_FragCoord.xy);
  if (uFloorFade > 0.999) {
    gl_FragColor = vec4(bg, 1.0);
    return;
  }
  float r = length(vWorldPos.xz - uSpotCenter);
  float spot = 1.0 - smoothstep(0.32, 0.95, r);
  vec2 shadowUv = (vWorldPos.xz - uShadowRect.xy) / uShadowRect.zw;
  shadowUv.y = 1.0 - shadowUv.y;
  vec2 contactUv = (vWorldPos.xz - uContactRect.xy) / uContactRect.zw;
  contactUv.y = 1.0 - contactUv.y;
  float shd = texture2D(uFloorShadow, shadowUv).r;
  float contact = texture2D(uContactShadow, contactUv).r;
  vec3 col = mix(bg, uFloorColor, spot * 0.85);
  col = mix(col, uShadowColor, clamp(shd * 0.55 + contact * 0.42, 0.0, 0.8) * (0.35 + 0.65 * spot));
  vec2 logoUv = (vWorldPos.xz - uLogoRect.xy) / uLogoRect.zw;
  if (logoUv.x > 0.0 && logoUv.x < 1.0 && logoUv.y > 0.0 && logoUv.y < 1.0) col = mix(col, uShadowColor, texture2D(uLogoTex, vec2(logoUv.x, 1.0 - logoUv.y)).a * 0.5);
  vec2 puddleUv = (vWorldPos.xz - uPuddleRect.xy) / uPuddleRect.zw;
  vec2 edgeFade = smoothstep(vec2(0.0), vec2(0.12), puddleUv) * smoothstep(vec2(1.0), vec2(0.88), puddleUv);
  float puddle = texture2D(uPuddleTex, puddleUv).r * edgeFade.x * edgeFade.y;
  float wet = smoothstep(0.07, 0.24, puddle);
  float ripple = 0.0;
  for (int i = 0; i < 16; i++) {
    vec4 rp = uRipples[i];
    float age = uTime - rp.z;
    if (age < 0.0 || age > 1.1) continue;
    float radius = 0.005 + age * 0.12;
    float d = length(vWorldPos.xz - rp.xy);
    ripple += exp(-pow((d - radius) / (0.0022 + age * 0.0045), 2.0)) * (1.0 - age / 1.1) * rp.w;
  }
  col = mix(col, col * vec3(0.80, 0.80, 0.88), wet * 0.75);
  float puddleRim = smoothstep(0.07, 0.12, puddle) * (1.0 - smoothstep(0.12, 0.24, puddle));
  col += vec3(1.0) * (wet * 0.05 + puddleRim * 0.10 + ripple * 0.42 * (0.35 + 0.65 * wet));
  gl_FragColor = vec4(mix(col, bg, uFloorFade), 1.0);
}
#else
uniform sampler2D uMirror;
uniform float uMirrorStrength, uPuddleLight;
uniform vec4 uMarkColor;
void main() {
  vec3 ro = cameraPosition, rd = normalize(vWorldPos - ro);
  float dist = length(vWorldPos - ro);
  if (floorOccluded(ro, rd, dist)) discard;
  vec3 col = floorColor(vWorldPos, rd, dist);
  vec2 shadowUv = (vWorldPos.xz - uShadowRect.xy) / uShadowRect.zw;
  shadowUv.y = 1.0 - shadowUv.y;
  vec2 contactUv = (vWorldPos.xz - uContactRect.xy) / uContactRect.zw;
  contactUv.y = 1.0 - contactUv.y;
  float shd = texture2D(uFloorShadow, shadowUv).r, contact = texture2D(uContactShadow, contactUv).r;
  col = mix(col, uShadowColor, clamp(shd * 0.55 + contact * 0.42, 0.0, 0.8));
  vec2 logoUv = (vWorldPos.xz - uLogoRect.xy) / uLogoRect.zw;
  if (logoUv.x > 0.0 && logoUv.x < 1.0 && logoUv.y > 0.0 && logoUv.y < 1.0) col = mix(col, uMarkColor.rgb, texture2D(uLogoTex, vec2(logoUv.x, 1.0 - logoUv.y)).a * uMarkColor.a);
  vec2 puddleUv = (vWorldPos.xz - uPuddleRect.xy) / uPuddleRect.zw;
  vec2 edgeFade = smoothstep(vec2(0.0), vec2(0.12), puddleUv) * smoothstep(vec2(1.0), vec2(0.88), puddleUv);
  float puddle = texture2D(uPuddleTex, puddleUv).r * edgeFade.x * edgeFade.y;
  float wet = smoothstep(0.07, 0.24, puddle);
  float ripple = 0.0;
  vec2 rippleGrad = vec2(0.0);
  for (int i = 0; i < 16; i++) {
    vec4 rp = uRipples[i];
    float age = uTime - rp.z;
    if (age < 0.0 || age > 1.1) continue;
    float radius = 0.005 + age * 0.12;
    vec2 dv = vWorldPos.xz - rp.xy;
    float d = length(dv);
    float ring = exp(-pow((d - radius) / (0.0022 + age * 0.0045), 2.0)) * (1.0 - age / 1.1) * rp.w;
    ripple += ring;
    rippleGrad += dv / max(d, 1e-4) * ring;
  }
  col = mix(col, col * vec3(0.80, 0.80, 0.88), wet * 0.75);
  if (uMirrorStrength > 0.0) {
    vec2 px = 1.0 / uResolution, mirrorUv = gl_FragCoord.xy * px + rippleGrad * px * 9.0;
    vec4 refl = texture2D(uMirror, mirrorUv) * 0.28 + (texture2D(uMirror, mirrorUv + px * vec2(2.6, 1.0)) + texture2D(uMirror, mirrorUv - px * vec2(2.6, 1.0)) + texture2D(uMirror, mirrorUv + px * vec2(-1.0, 3.4)) + texture2D(uMirror, mirrorUv - px * vec2(-1.0, 3.4))) * 0.18;
    float fres = (0.22 + 0.78 * pow(1.0 - clamp(-rd.y, 0.0, 1.0), 3.0)) * uMirrorStrength * mix(1.0, 1.25, wet);
    col = col * (1.0 - min(refl.a * fres, 1.0)) + refl.rgb * fres;
  }
  float puddleRim = smoothstep(0.07, 0.12, puddle) * (1.0 - smoothstep(0.12, 0.24, puddle));
  col += vec3(1.0) * ((wet * 0.05 + puddleRim * 0.10) * uPuddleLight + ripple * 0.42 * (0.35 + 0.65 * wet));
  col = applyAtmosphere(col, rd, gl_FragCoord.xy);
  if (uFloorFade > 0.0) col = mix(col, applyAtmosphere(traceEnvironment(ro, rd, false), rd, gl_FragCoord.xy), uFloorFade);
  gl_FragColor = vec4(col, 1.0);
}
#endif
`,os=`
${Cn}uniform vec3 uProjDir;
varying float vHeight;
void main() {
  mat3 jac;
  vec4 world = modelMatrix * vec4(skinPosition(position, jac), 1.0);
  vHeight = world.y;
  vec3 p = world.xyz - uProjDir * (world.y / max(uProjDir.y, 0.2));
  p.y = 0.0;
  gl_Position = projectionMatrix * viewMatrix * vec4(p, 1.0);
}
`,ss=`
uniform float uContactMode, uOpacity;
varying float vHeight;
void main() {
  gl_FragColor = vec4((uContactMode > 0.5 ? exp(-max(vHeight, 0.0) / 0.028) : 1.0) * uOpacity);
}
`;function cs(e,t=()=>performance.now()){let n=new WeakMap,r=e=>{let t=n.get(e);return t||(t={active:null,pending:null,drawn:!0,asked:-1/0},n.set(e,t)),t},i=e=>{let t=e.getContext?.();return t&&typeof t.createQuery==`function`?t:null};return e.onBeforeRender=(e,n,a)=>{let o=i(e),s=r(a);s.asked=t(),o&&!s.pending&&(s.active=o.createQuery(),s.active&&o.beginQuery(o.ANY_SAMPLES_PASSED,s.active))},e.onAfterRender=(e,t,n)=>{let a=i(e),o=r(n);a&&o.active&&(a.endQuery(a.ANY_SAMPLES_PASSED),o.pending=o.active,o.active=null)},{drawn:(e,t)=>{let n=i(e),a=r(t);return n&&a.pending&&n.getQueryParameter(a.pending,n.QUERY_RESULT_AVAILABLE)&&(a.drawn=!!n.getQueryParameter(a.pending,n.QUERY_RESULT),n.deleteQuery(a.pending),a.pending=null),a.drawn},due:(e,t,n)=>t-r(e).asked>=n,assume:e=>{e?Object.assign(r(e),{drawn:!0,pending:null}):n=new WeakMap}}}function ls(e,t,n){let r=[];for(let n=0;n<e.length;n+=3)Math.abs(Lo(e[n],e[n+1],e[n+2])-t)<.012&&r.push([e[n],e[n+2]]);if(!r.length)return{center:[0,0],radii:Array.from({length:n},()=>0)};let i=r.map(([e])=>e),a=r.map(([,e])=>e),o=[(Math.min(...i)+Math.max(...i))/2,(Math.min(...a)+Math.max(...a))/2],s=Array.from({length:n},()=>0),c=Array.from({length:n},()=>0);for(let[e,t]of r){let r=(Math.atan2(t-o[1],e-o[0])/(2*Math.PI)+.5)*n,i=Math.round(r)%n;s[i]+=Math.hypot(e-o[0],t-o[1]),c[i]++}let l=s.map((e,t)=>c[t]?e/c[t]:NaN);for(let e=0;e<n;e++)if(Number.isNaN(l[e]))for(let t=1;t<n;t++){let r=[l[(e+t)%n],l[(e-t+n)%n]].filter(e=>!Number.isNaN(e));if(r.length){l[e]=r.reduce((e,t)=>e+t,0)/r.length;break}}return{center:o,radii:l}}var us=`
${Cn}${Uo}attribute vec3 legTangent;
uniform vec2 uResolution;
uniform vec3 uKeyDir;
uniform float uLineWidth, uIsSkin;
varying vec3 vRestPos, vWorldPos;
varying float vFadeHeight, vFacing, vKeyLit;
void main() {
  mat3 jac;
  vec3 p = skinPosition(position, jac);
  vec3 n = skinNormal(jac, normal);
  // The line goes around the surface as the leg's own passes draw it, pressed in by the cuff.
  if (uIsSkin < 0.5) pressCuff(position.y, normalize(jac * legTangent), p, n);
  vec4 world = modelMatrix * vec4(p, 1.0);
  // How the surface the line goes around faces the lamp.
  vKeyLit = dot(normalize(mat3(modelMatrix) * n), uKeyDir);
  vRestPos = position;
  vWorldPos = world.xyz;
  vFadeHeight = ${Bo};
  vec4 clip = projectionMatrix * viewMatrix * world;
  vec3 nView = normalize(mat3(viewMatrix) * mat3(modelMatrix) * n);
  vFacing = dot(nView, normalize(-(viewMatrix * world).xyz));
  vec2 dir = normalize((projectionMatrix * vec4(nView, 0.0)).xy + 1e-6);
  vec2 push = dir * uLineWidth * 2.0 / uResolution * clip.w;
  clip.xy += push;
  // Where the line is in the world: pushed out as well, so that what the eye sees it through is told for the
  // line of sight through the pixel it is drawn at.
  vWorldPos += vec3(push.x / projectionMatrix[0][0], push.y / projectionMatrix[1][1], 0.0) * mat3(viewMatrix);
  gl_Position = clip;
}
`,ds=`
uniform vec3 uOutlineColor, uSkinOutlineColor;
uniform float uCuffY, uHasCuff, uIsSkin, uFadeStart, uFadeEnd, uOpacity, uSilhouette, uClip;
varying vec3 vRestPos, vWorldPos;
varying float vFadeHeight, vFacing, vKeyLit;
// The line fades out this much (m) below the leg's top, and the line around the top begins this much below
// where the top begins to fade.
const float LINE_FADES_BELOW = 0.03, TOP_LINE_BELOW = ${Fo[1].toFixed(3)};
${Vo}${Ao}void main() {
  ${Ho(`vRestPos`)}

  // The line is drawn from back faces. With uSilhouette, only where the surface really turns away from the
  // viewer: small folds in the skin, like the one at the base of a toenail, draw no line.
  if (uSilhouette > 0.5 && vFacing > 0.1) discard;
  // The line around a leg that fades out at its top is drawn in two passes: around the solid leg, and around
  // its top (see addOutline in createStage). The top's begins where the lid tells everything that is seen
  // through the leg's top, and the line has not begun to fade.
#ifdef SOLID_LINE
  if (vFadeHeight > uFadeStart - TOP_LINE_BELOW) discard;
#endif
#ifdef TOP_LINE
  if (vFadeHeight <= uFadeStart - TOP_LINE_BELOW) discard;
#endif
  float skinMix = uIsSkin > 0.5 ? 1.0 : (uHasCuff > 0.5 ? smoothstep(-0.004, 0.0, vRestPos.y - uCuffY) : 0.0);
  float alpha = (1.0 - smoothstep(uFadeStart - LINE_FADES_BELOW, uFadeEnd - LINE_FADES_BELOW, vFadeHeight)) * uOpacity;
  // No line around what is not drawn: the leg's outside, from the ankle up, seen through the leg's own top (see
  // the leg's depth shader).
  if (seenThroughTop(vWorldPos, uFadeStart)) alpha *= 1.0 - ${Oo};
  if (alpha < 0.004) discard;
  // The line is lit as the surface it goes around is: by the lamp on the side that faces it, and by the room
  // alone on the other.
  gl_FragColor = vec4(mix(uOutlineColor, uSkinOutlineColor, skinMix) * roomLight(vKeyLit, 1.0), alpha);
}
`,fs=`
varying vec2 vUv;
void main() {
  vUv = uv;
  gl_Position = vec4(position.xy, 0.0, 1.0);
}
`,ps=`
uniform sampler2D uBlurTex;
uniform vec2 uBlurStep;
varying vec2 vUv;
void main() {
  float sum = 0.0, wsum = 0.0;
  for (int i = -8; i <= 8; i++) {
    float w = exp(-float(i * i) / 18.0);
    sum += texture2D(uBlurTex, vUv + uBlurStep * float(i)).r * w;
    wsum += w;
  }
  gl_FragColor = vec4(sum / wsum);
}
`,ms=`
${Cn}varying float vFadeHeight;
void main() {
  mat3 jac;
  vFadeHeight = ${Bo};
  gl_Position = projectionMatrix * viewMatrix * modelMatrix * vec4(skinPosition(position, jac), 1.0);
}
`,hs=`
uniform float uFadeEnd;
varying float vFadeHeight;
void main() {
  if (vFadeHeight >= uFadeEnd) discard;
  gl_FragColor = vec4(1.0);
}
`,gs=`
uniform float uFadeStart, uFadeEnd;
varying float vFadeHeight;
void main() {
  if (vFadeHeight >= uFadeEnd) discard;
  gl_FragColor = vec4(1.0 - smoothstep(uFadeStart, uFadeEnd, vFadeHeight), 1.0, 1.0 - gl_FragCoord.z, 1.0);
}
`,_s=`
uniform sampler2D uColorTex, uDepthTex;
uniform vec2 uResolution;
varying vec2 vUv;
vec3 compressHighlights(vec3 c) {
  return mix(c, 0.82 + 0.18 * (1.0 - exp(-(c - 0.82) / 0.18)), step(0.82, c));
}
vec3 linearToSrgb(vec3 c) {
  c = max(c, 0.0);
  return mix(c * 12.92, 1.055 * pow(c, vec3(1.0 / 2.4)) - 0.055, step(vec3(0.0031308), c));
}
void main() {
  vec3 col = texture2D(uColorTex, vUv).rgb;
  col = compressHighlights(col);
  vec2 cuv = vUv - 0.5;
  col *= 1.0 - dot(cuv, cuv) * 0.22;
  gl_FragColor = vec4(linearToSrgb(col), 1.0);
  gl_FragDepth = texture2D(uDepthTex, vUv).r;
}
`;function vs(e){let t=document.createElement(`canvas`);t.width=t.height=64;let n=t.getContext(`2d`);n.fillStyle=`#000`,n.fillRect(0,0,64,64),n.lineCap=`round`;let r=(e,t,r,i,a,o)=>{n.strokeStyle=o,n.lineWidth=a,n.beginPath(),n.moveTo(e,t),n.lineTo(r,i),n.stroke()};for(let e of[-64,0,64])for(let[t,n]of[[19.2,`#7a7a7a`],[12.8,`#d6d6d6`],[4.48,`#ffffff`]])r(5.12,e+1.28,30.08,e+58.88,t,n),r(58.88,e+1.28,33.92,e+58.88,t,n);let i=n.getImageData(0,0,64,64).data,a=0;for(let e=0;e<i.length;e+=4)a+=i[e];let o=new S(t);return o.userData.mean=a/(i.length/4)/255,o.wrapS=o.wrapT=h,o.minFilter=C,o.magFilter=oe,o.anisotropy=Math.min(8,e.capabilities.getMaxAnisotropy()),o.colorSpace=``,o}function ys(e){let t=document.createElement(`canvas`);t.width=t.height=512;let n=t.getContext(`2d`);n.fillStyle=`#000`,n.fillRect(0,0,512,512),n.fillStyle=`#fff`;let r=(e,t,r)=>{n.save(),n.translate(e*256+128,(1-t)*256+128),r(128),n.restore()};r(0,0,e=>{n.beginPath(),n.moveTo(0,e*.78),n.bezierCurveTo(-e*1.25,-e*.05,-e*.62,-e*.95,0,-e*.32),n.bezierCurveTo(e*.62,-e*.95,e*1.25,-e*.05,0,e*.78),n.fill()}),r(1,0,e=>{n.beginPath();for(let t=0;t<10;t++){let r=-Math.PI/2+t*Math.PI/5,i=t%2?e*.38:e*.9;n.lineTo(Math.cos(r)*i,Math.sin(r)*i)}n.closePath(),n.fill()}),r(0,1,e=>{n.beginPath(),n.ellipse(0,e*.3,e*.5,e*.4,0,0,7),n.fill();for(let[t,r,i]of[[-.56,-.12,-.4],[-.2,-.5,-.12],[.2,-.5,.12],[.56,-.12,.4]])n.beginPath(),n.ellipse(t*e,r*e,e*.17,e*.24,i,0,7),n.fill()}),r(1,1,e=>{n.font=`700 `+Math.round(e*.82)+`px "PingFang SC", "Microsoft YaHei", "Noto Sans CJK SC", sans-serif`,n.textAlign=`center`,n.textBaseline=`middle`,n.fillText(`雨丝`,0,e*.04)});let i=new S(t);return i.minFilter=C,i.magFilter=oe,i.anisotropy=Math.min(4,e.capabilities.getMaxAnisotropy()),i.colorSpace=``,i}function bs(e){let t=document.createElement(`canvas`);t.width=1024,t.height=128;let n=t.getContext(`2d`);n.fillStyle=`#fff`,n.textAlign=`center`,n.textBaseline=`middle`,n.font=`300 50px "Helvetica Neue", "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif`,`letterSpacing`in n&&(n.letterSpacing=`12px`),n.fillText(`雨丝  ·  NEWTON QUAN`,512,66);let r=new S(t);return r.minFilter=C,r.anisotropy=Math.min(8,e.capabilities.getMaxAnisotropy()),r.colorSpace=``,r}var xs={restore:25,line:27,fadeFirst:30,topLine:32,fadeSecond:40,inside:45,throughFirst:46,throughSecond:48,last:50},Ss=Eo+Do+.01,Cs=Eo+Do-.01,ws=[.25,.35],Ts=30,Es=.6,$=e=>new w(e);function Ds(e,t){let n=new u,s=new i(1,1),f=vs(e),p=new M(new Uint8Array([0,0,0,255]),1,1);p.needsUpdate=!0;let m={uTopColor:{value:$(`#f6f2f6`)},uBottomColor:{value:$(`#e4dce8`)},uGlowColor:{value:$(`#3a3438`)},uResolution:{value:s},uBackdropTime:{value:0},uPixelAngle:{value:.001},uFocusDist:{value:2},uRain:{value:0},uFloorFade:{value:0}},h={uKeyDir:{value:new b(-.5,.75,.45).normalize()},uKeyColor:{value:$(`#fffaf4`)},uRimDir:{value:new b(.75,.25,-.6).normalize()},uRimColor:{value:$(`#d8e4ff`)},uFillTop:{value:new b(1,.99,1)},uFillBottom:{value:new b(.8,.76,.86)},uRoomLight:{value:new b(1,1,1)},uRim2Dir:{value:new b(0,0,1)},uRim2Color:{value:$(`#000000`)},uEnvLo:{value:new b(.55,.53,.62)},uEnvHi:{value:new b(1.5,1.48,1.55)},uEnvAColor:{value:new b},uEnvADir:{value:new b(0,1,0)},uEnvBColor:{value:new b},uEnvBDir:{value:new b(0,1,0)},uCaustic:{value:0},uMirrorFlipY:{value:1},uMirrorFalloff:{value:0}},g=Array.from({length:5},(e,n)=>t.nails[n]??{center:[0,-9,0],normal:[0,1,0],forward:[0,0,1],half:[1,1]}),x={uSkinLit:{value:$(`#ffebe3`)},uSkinShade:{value:$(`#eec4bc`)},uSkinScatter:{value:$(`#ffae9f`)},uKnitTex:{value:f},uKnitMean:{value:f.userData.mean},uNailCenter:{value:g.map(e=>new l(...e.center,1/e.half[0]))},uNailForward:{value:g.map(e=>new l(...e.forward,1/e.half[1]))},uNailNormal:{value:g.map(e=>new b(...e.normal))},uDecalAtlas:{value:ys(e)},uWetMap:{value:p},uTime:{value:0},uHighlightFalloff:{value:.94}},S=e=>new d({vertexShader:bo,fragmentShader:xo,uniforms:m,defines:{SCENE:e},depthTest:!1,depthWrite:!1}),E=new v(new j(2,2),S(0));E.frustumCulled=!1,E.renderOrder=-10,n.add(E);let D={type:ee,depthBuffer:!1},O=new y(640,640,D),A=new y(640,640,D),N=new y(640,640,D),P=new l(-.65,-.72,1.3,1.3),F=Array.from({length:16},()=>new l(0,0,-10,0)),I={...m,uFloorShadow:{value:O.texture},uContactShadow:{value:A.texture},uPuddleTex:{value:p},uShadowRect:{value:P.clone()},uContactRect:{value:P},uPuddleRect:{value:new l(-.4,-.37,.8,.8)},uLogoTex:{value:bs(e)},uLogoRect:{value:new l(-.15,.27,.3,.0375)},uFloorColor:{value:$(`#ece4ee`)},uShadowColor:{value:$(`#b7a6c4`)},uSpotCenter:{value:new i(-.005,.05)},uRipples:{value:F},uTime:{value:0},uFloorFade:m.uFloorFade,uMirror:{value:p},uMirrorStrength:{value:0},uPuddleLight:{value:1},uMarkColor:{value:new l(0,0,0,.5)}},re=e=>new d({vertexShader:is,fragmentShader:as,uniforms:I,defines:{SCENE:e}}),se=new v(new te(1.6,96),re(0));se.rotation.x=-Math.PI/2,se.renderOrder=-5,n.add(se);let L=new u,ce={uProjDir:{value:new b},uContactMode:{value:0}},le=matchMedia(`(pointer: coarse)`).matches?640:1024,ue={uCastShadowMatrix:{value:new ie},uCastShadowTexel:{value:1/le},uCastShadowDepth:{value:1}},R=new o(-1,1,1,-1,.1,6),de=[0,1].map(()=>{let e=new T(le,le);return e.compareFunction=515,e.minFilter=e.magFilter=oe,new y(le,le,{depthTexture:e,type:ee,generateMipmaps:!0,minFilter:C})});{let t=e.getRenderTarget();for(let t of de)e.setRenderTarget(t),e.clear();e.setRenderTarget(t)}let fe={value:$(`#a06a66`)},pe={value:1.6},z=new u,me=new ie().makeScale(1,-1,1),he=new y(4,4,{type:ee});I.uMirror.value=he.texture;let ge={transparent:!0},_e=At(),ve=2*Fa.worn,ye=e=>e.hasCuff&&t.stockingAtCuff.get(e.cuffY)||t.stocking,be=(e,t=!1)=>{let n=new Map;return r=>{let i=n.get(r);if(!i){i=new k;for(let[e,t]of Object.entries(r.attributes))i.setAttribute(e,t);let a=r.attributes.position,o=r.index.array,s=[];for(let t=0;t<o.length;t+=3){let n=[a.getY(o[t]),a.getY(o[t+1]),a.getY(o[t+2])];e(Math.min(...n),Math.max(...n))&&s.push({top:Math.max(...n),corners:[o[t],o[t+1],o[t+2]]})}t&&s.sort((e,t)=>t.top-e.top),i.setIndex(s.flatMap(e=>e.corners)),n.set(r,i)}return i}},xe=be((e,t)=>t>Es),Se=be(e=>e<Ss),Ce=be((e,t)=>t>Cs,!0),we=new Map,Te=e=>{let n=we.get(e);return n||(n=ls(t.stocking.attributes.position.array,e,32),we.set(e,n)),n},Ee=t.forefoot?Ea(t.stocking):null,De=t.forefoot?Ea(t.stockingLow):null;function Oe(e){let r={uToeRot:{value:new a},uAnkleRot:{value:new a},uKneeRot:{value:new a},uRigOn:{value:0}},o=Ot(Pe),s={uDye:{value:$(o.dye)},uDye2:{value:$(o.dye2)},uSheenColor:{value:$(o.sheen)},uStripe:{value:o.stripe},uShade:{value:new b(...o.shade)},uThrough:{value:o.through},uSheenAmount:{value:o.sheenAmt},uDenier:{value:o.denier},uPattern:{value:o.pattern},uGloss:{value:o.gloss},uCuffY:{value:o.cuffY},uHasCuff:{value:o.hasCuff},uCuffBulge:{value:o.cuffPress},uClip:{value:0},uUnder:{value:0},uOverlay:{value:0},uCuffStyle:{value:o.cuff},uBand:{value:o.band},uGarter:{value:o.garter},uToe:{value:o.toe},uPrint:{value:o.print},uMirror:{value:e===0?1:-1},uMatWet:{value:new l(...o.mat)},uMatKnit:{value:new l(...o.mat2)},uSecret:{value:new l(0,0,0,0)},uWetDye:{value:new l(0,0,0,0)},uFadeStart:{value:o.fade0},uFadeEnd:{value:o.fade1},uRestFromWorld:{value:new ie},uLidC:{value:new i(...Te(o.fade0).center)},uLidR:{value:Te(o.fade0).radii},uInto:{value:1},uOpacity:{value:1},uWetMapSlot:{value:new i(.5,e*.5)},uCastShadowMap:{value:de[1-e].depthTexture},uCastShadowCover:{value:de[1-e].texture},uCastShadowStrength:{value:0},...ue},f={...h,...x,...s,...r,uCover:{value:0},uTowardEye:{value:0}},p=new ne;p.matrixAutoUpdate=!1,n.add(p);let g=e=>{let t=new ne;return t.matrixAutoUpdate=!1,t.matrix=p.matrix,t.renderOrder=e,n.add(t),t},_=g(xs.line),y=g(xs.fadeFirst),S=g(xs.topLine),C=g(xs.inside),w=g(xs.last),T=g(xs.restore),E=g(xs.throughFirst),D=(e,t,n)=>{let r=new v(e,t);return r.frustumCulled=!1,r.renderOrder=n,p.add(r),r},O=(e,t,n,r={})=>{let i={...f,uIsSkin:{value:t},...r},a=n?{polygonOffset:!0,polygonOffsetFactor:0,polygonOffsetUnits:2}:{};return[D(e,new d({vertexShader:Wo,fragmentShader:Go,uniforms:i,side:2,colorWrite:!1,...ge,...a}),0),D(e,new d({vertexShader:Wo,fragmentShader:Ko,uniforms:i,side:2,depthFunc:4,depthWrite:!1,...ge,...a}),1)]},[k,A,j]=[1<<2*e,2<<2*e,16<<e],M=(e,t,n=0,r=514)=>({stencilWrite:!0,stencilFunc:r,stencilRef:e,stencilFuncMask:t,stencilWriteMask:n,stencilZPass:c}),ee=([e,t])=>{let n=(e,t,n={})=>{let r=new d;return ae.prototype.copy.call(r,e.material),r.vertexShader=e.material.vertexShader,r.fragmentShader=e.material.fragmentShader,r.uniforms=e.material.uniforms,r.defines=t,r.setValues(n),r},r=(t,n,r,i=e=>e)=>{let a=new v(i(e.geometry),n);return a.frustumCulled=!1,a.renderOrder=r,t.add(a),a},i={polygonOffset:!0,polygonOffsetFactor:-4,polygonOffsetUnits:-4},a={FADE_ZONE:1},o=n(t,{});t.material.defines={HIGH_PART:1},t.geometry=Ce(t.geometry);let s=n(t,a,{depthFunc:3}),c=n(t,{LOW_PART:1}),l=n(t,{LEG_INSIDE:1},{...i,depthFunc:3,depthWrite:!0}),u=n(e,{CURTAIN:1},{depthFunc:2,depthWrite:!1,...M(k,255,k,519)});t.material.setValues(M(0,k));let f=n(e,{},{depthFunc:4,depthWrite:!1,...M(k|A,k,A)}),m=n(e,{FAR_PLANE:1},{depthFunc:1,...M(A,A)}),h=n(e,{},M(0,A)),g={colorWrite:!0,blending:5,blendEquation:100,blendSrc:200,blendDst:201,blendSrcAlpha:201},_=n(e,{},{...g,blendDstAlpha:200,...M(A,A)}),b=n(e,{CURTAIN:1,VEIL:1},{...g,blendEquationAlpha:103,blendDstAlpha:201,depthFunc:2,depthWrite:!1,...M(A,A)}),x=n(t,{HIGH_PART:1},{blending:5,blendEquation:100,blendSrc:206,blendDst:207,blendSrcAlpha:200,blendDstAlpha:201,...M(A,A)});return{low:r(p,c,0,Se),curtain:r(p,u,0,xe),gone:r(p,f,0,Ce),erase:r(p,m,0,Ce),restore:r(T,h,0),fade:r(y,s,0,xe),inside:r(C,l,0,Ce),through:[r(E,_,0,Ce),r(E,b,1,xe),r(E,x,2,Ce)],topMark:r(S,n(e,{CURTAIN:1},{...i,depthWrite:!1,...M(j,255,j,519)}),0,xe),topDepth:r(w,n(e,{CURTAIN:1},i),0,xe),mirrored:[o,s],solid:[o,t.material]}},te={uKeyDir:h.uKeyDir,uRoomLight:h.uRoomLight,uResolution:m.uResolution,uLineWidth:pe,uOutlineColor:{value:$(o.outline)},uSkinOutlineColor:fe,uCuffY:s.uCuffY,uHasCuff:s.uHasCuff,uCuffBulge:s.uCuffBulge,uClip:{value:0},uSilhouette:{value:0},uFadeStart:s.uFadeStart,uFadeEnd:s.uFadeEnd,uRestFromWorld:s.uRestFromWorld,uLidC:s.uLidC,uLidR:s.uLidR,uOpacity:s.uOpacity,...r},N=(e,t,n={},r)=>{let i=D(e,new d({vertexShader:us,fragmentShader:ds,uniforms:{...te,uIsSkin:{value:t},...n},defines:r?.defines??{},side:1,...ge,...r?.options}),r?.renderOrder??2);return r?.group.add(i),i},P=O(ye(o),0,!1),F=ee(P),I=N(ye(o),0,{},{group:_,renderOrder:0,defines:{SOLID_LINE:1},options:M(0,A)}),re=[{group:S,options:M(0,j)},{group:w,options:{}}].map(({group:e,options:t})=>N(xe(ye(o)),0,{},{group:e,renderOrder:1,defines:{TOP_LINE:1},options:{depthWrite:!1,...t}})),oe={uUnder:{value:0},uClip:{value:-1},uCover:{value:1}},se=t.forefoot?O(t.forefoot,0,!0,oe):[],le=t.forefoot?N(t.forefoot,0,{uClip:oe.uClip,uSilhouette:{value:1}}):null,R=Ee?O(Ee,0,!1,{uClip:{value:-1}}):[],me=t.forefoot&&Ee?[D(Ee,new d({vertexShader:Wo,fragmentShader:Go,uniforms:{...f,uIsSkin:{value:0},uClip:{value:-1},uTowardEye:{value:-ve}},side:2,colorWrite:!1,...ge}),-2.5),D(t.forefoot,new d({vertexShader:Wo,fragmentShader:Ko,uniforms:{...f,uIsSkin:{value:0},uUnder:oe.uUnder,uClip:{value:-1}},side:2,depthFunc:4,depthWrite:!1,polygonOffset:!0,polygonOffsetFactor:0,polygonOffsetUnits:2,...ge}),-2)]:[];R.length&&(R[0].renderOrder=-1);let he=new ne;he.matrixAutoUpdate=!1,z.add(he);let be=(e,t,n)=>{let r=new v(e,t.material);return r.frustumCulled=!1,r.renderOrder=n,he.add(r),r},we=[...P,be(t.stockingLow,P[0],0),be(t.stockingLow,{material:F.mirrored[0]},1)];t.forefoot&&(se.push(be(t.forefoot,se[0],0),be(t.forefoot,me[1],1)),R.push(be(De,R[0],-1),be(De,R[1],1))),be(t.stockingLow,{material:F.mirrored[1]},4);let Oe={...h,...r,uBowMatrix:{value:new ie},uBowColor:{value:$(`#f6f3f4`)},uBowShade:{value:new b(.8,.74,.86)},uCuffY:s.uCuffY,uCuffBulge:s.uCuffBulge,uFadeStart:s.uFadeStart,uFadeEnd:s.uFadeEnd,uOpacity:s.uOpacity},B=D(_e,new d({vertexShader:ns,fragmentShader:rs,uniforms:Oe,side:2,...ge}),1.5);B.visible=!1;let ke=new v(t.stockingLow,new d({vertexShader:os,fragmentShader:ss,uniforms:{...ce,uOpacity:s.uOpacity,...r},depthTest:!1,depthWrite:!1,side:2,blending:5,blendEquation:104,blendSrc:201,blendDst:201}));ke.frustumCulled=!1,ke.matrixAutoUpdate=!1,L.add(ke);let Ae=new v(t.stockingLow,new d({vertexShader:ms,fragmentShader:hs,uniforms:{...r,uFadeStart:s.uFadeStart,uFadeEnd:s.uFadeEnd},side:2,colorWrite:!1}));Ae.frustumCulled=!1,Ae.matrixAutoUpdate=!1;let je=new v(t.stockingLow,new d({vertexShader:ms,fragmentShader:gs,uniforms:Ae.material.uniforms,side:2,depthTest:!1,depthWrite:!1,blending:5,blendEquation:104,blendSrc:201,blendDst:201}));je.frustumCulled=!1,Ae.add(je);let Me=new u;return Me.add(Ae),{index:e,group:p,late:[T,_,y,S,C,E,w],fadeGroup:y,throughGroup:E,topLine:{behind:[F.topMark,re[0]],front:[re[1]]},restore:F.restore,aroundStocking:[F.low,F.curtain,F.gone,F.erase],topParts:[F.curtain,F.fade,F.topMark,...re,F.through[1],F.topDepth],intoParts:[F.inside],askParts:[F.curtain,F.gone],ask:!0,throughParts:[F.low,F.erase,...F.through],gone:cs(F.gone),solid:F.solid,into:!0,through:!0,behind:!1,lowParts:[F.low],highParts:[P[1],F.gone,F.erase,F.inside,F.through[0],F.through[2]],mirror:he,rig:r,fabric:s,outlineUniforms:te,stocking:P[1],stockingParts:we,cuffParts:[P[0],F.restore,I],stockingFrontParts:R,bare:!1,forefootUnder:oe.uUnder,forefootClip:oe.uClip,forefootParts:se,forefootNearParts:me,forefootOutline:le,shadow:ke,caster:Ae,castScene:Me,bow:B,bowU:Oe,matrix:p.matrix}}let B=[Oe(0),Oe(1)];B.forEach(je);function ke(e,t,n){let r=B[e];r.rig.uToeRot.value.set(...t.T),r.rig.uAnkleRot.value.set(...t.A),r.rig.uKneeRot.value.set(...t.K),r.rig.uRigOn.value=t.on,r.group.matrix.fromArray(n),r.group.matrixWorldNeedsUpdate=!0;for(let e of r.late)e.matrixWorldNeedsUpdate=!0;r.fabric.uRestFromWorld.value.copy(r.group.matrix).invert(),r.mirror.matrix.fromArray(n).premultiply(me),r.mirror.matrixWorldNeedsUpdate=!0,r.shadow.matrix.fromArray(n),r.shadow.matrixWorldNeedsUpdate=!0,r.caster.matrix.fromArray(n),r.caster.matrixWorldNeedsUpdate=!0}function Ae(e,t){e.stockingParts.forEach((e,n)=>{e.renderOrder=t+n%2}),e.aroundStocking.forEach((e,n)=>{e.renderOrder=t+[.1,.2,1.1,1.2][n]})}function je(e){if(!t.forefoot){Ae(e,0);return}let n=e.bare?0:_.smoothstep(e.fabric.uOpacity.value,.9,1),r=n>0;e.fabric.uClip.value=e.bare||r?1:0,e.outlineUniforms.uClip.value=+!!e.bare,e.fabric.uOverlay.value=n,e.forefootUnder.value=+!e.bare,e.forefootClip.value=e.bare?-1:-.1,Ae(e,r?-6:0),e.forefootParts.forEach((t,n)=>{t.visible=e.bare||r,t.renderOrder=n%2-(e.bare?0:4)});for(let t of[...e.stockingFrontParts,...e.forefootNearParts])t.visible=r;e.forefootOutline.visible=e.bare}function Me(e,t){let n=B[e];n.fabric.uOpacity.value=t,je(n),n.group.visible=n.shadow.visible=n.mirror.visible=t>.003;for(let e of n.late)e.visible=n.group.visible}function Ne(e){for(let t=0;t<2;t++){let n=e===t;B[t].group.renderOrder=B[t].mirror.renderOrder=n?20:10,B[t].fadeGroup.renderOrder=n?xs.fadeSecond:xs.fadeFirst;for(let e of B[t].topLine.behind)e.visible=!n;for(let e of B[t].topLine.front)e.visible=n;B[t].throughGroup.renderOrder=n?xs.throughSecond:xs.throughFirst,B[t].behind=!n}Le()}let Fe=new b;function Ie(e,t,n){B.forEach((r,i)=>{r.fabric.uInto.value=e[i],r.into=e[i]>0,r.through=r.into&&t[i],r.ask=r.into&&(r.through||n[i]);for(let e of r.intoParts)e.visible=r.into;for(let e of r.askParts)e.visible=r.ask;for(let e of r.throughParts)e.visible=r.through;r.restore.visible=r.behind&&e[1-i]>0&&t[1-i];let[a,o]=r.stockingParts;o.material=r.solid[+!!r.through],o.geometry=r.through?Ce(a.geometry):a.geometry})}let Le=()=>Ie(B.map(e=>e.fabric.uInto.value),B.map(e=>e.through),B.map(e=>e.ask));n.onBeforeRender=(e,t,n)=>{let r=performance.now(),i=B.map(e=>{Fe.setFromMatrixPosition(n.matrixWorld).applyMatrix4(e.fabric.uRestFromWorld.value);let t=e.fabric.uFadeStart.value,[r,i]=e.fabric.uLidC.value.toArray(),a=Fe.distanceTo(qe.set(r,Ro(t,r,i),i));return _.smoothstep((Lo(Fe.x,Fe.y,Fe.z)-t)/a,ws[0],ws[1])});Ie(i,B.map((t,r)=>(i[r]<=0&&t.gone.assume(n),t.gone.drawn(e,n))),B.map(e=>e.gone.due(n,r,Ts)))},Ne(0);let V=new o(P.x,P.x+P.z,-P.y,-(P.y+P.w),-2,2);V.position.set(0,1,0),V.up.set(0,0,-1),V.lookAt(0,0,0);function Re(e){V.left=e.x,V.right=e.x+e.z,V.top=-e.y,V.bottom=-(e.y+e.w),V.updateProjectionMatrix()}let ze=1.6;function Be(e,t){e.copy(P);let n=1/Math.max(t.y,.2),r=Math.hypot(1,t.x*n),i=Math.hypot(1,t.z*n),a=P.x,o=P.y,s=P.x+P.z,c=P.y+P.w,l=!1;if(Ge.forEach((e,u)=>{let d=e[0]-t.x*e[1]*n,f=e[2]-t.z*e[1]*n,p=Ke[u]*r,m=Ke[u]*i;(d-p<a||d+p>s||f-m<o||f+m>c)&&(l=!0,a=Math.min(a,d-p),s=Math.max(s,d+p),o=Math.min(o,f-m),c=Math.max(c,f+m))}),!l)return;let u=Math.min(ze*2,Math.max(s-a,c-o)),d=e=>_.clamp(e-u/2,-1.6,ze-u);e.set(d((a+s)/2),d((o+c)/2),u,u)}let Ve=new u,He=new o(-1,1,1,-1,0,1),H=new d({vertexShader:fs,fragmentShader:ps,uniforms:{uBlurTex:{value:null},uBlurStep:{value:new i}},depthTest:!1,depthWrite:!1}),U=new v(new j(2,2),H);U.frustumCulled=!1,Ve.add(U);let Ue=new b(0,1,0);function We(t,n,r,i){ce.uProjDir.value.copy(n),ce.uContactMode.value=r,e.setRenderTarget(t),e.clear(),e.render(L,V),H.uniforms.uBlurTex.value=t.texture,H.uniforms.uBlurStep.value.set(i/640,0),e.setRenderTarget(N),e.clear(),e.render(Ve,He),H.uniforms.uBlurTex.value=N.texture,H.uniforms.uBlurStep.value.set(0,i/640),e.setRenderTarget(t),e.clear(),e.render(Ve,He)}let Ge=[],Ke=[],qe=new b,Je=new ie().set(.5,0,0,.5,0,.5,0,.5,0,0,.5,.5,0,0,0,1);function Ye(e,t){Ge.length=0,Ke.length=0;for(let n of e)Ke.push(t?.[Ge.length]??.14),Ge.push(n)}function Ze(){let t=B[0].fabric.uOpacity.value>.003&&B[1].fabric.uOpacity.value>.003;if(B[0].fabric.uCastShadowStrength.value=t?B[1].fabric.uOpacity.value:0,B[1].fabric.uCastShadowStrength.value=t?B[0].fabric.uOpacity.value:0,!t||!Ge.length)return;let n=h.uKeyDir.value;R.position.set(0,.45,.05).addScaledVector(n,2.5),R.up.set(0,1,0),R.lookAt(0,.45,.05),R.updateMatrixWorld();let r=1/0,i=-1/0,a=1/0,o=-1/0,s=1/0,c=-1/0;for(let e of Ge)qe.set(e[0],e[1],e[2]).applyMatrix4(R.matrixWorldInverse),r=Math.min(r,qe.x),i=Math.max(i,qe.x),a=Math.min(a,qe.y),o=Math.max(o,qe.y),s=Math.min(s,-qe.z),c=Math.max(c,-qe.z);let l=.14;R.left=r-l,R.right=i+l,R.bottom=a-l,R.top=o+l,R.near=Math.max(.05,s-.3),R.far=c+.3,R.updateProjectionMatrix(),ue.uCastShadowDepth.value=R.far-R.near,ue.uCastShadowMatrix.value.multiplyMatrices(Je,R.projectionMatrix).multiply(R.matrixWorldInverse);for(let t=0;t<2;t++)e.setRenderTarget(de[t]),e.clear(),e.render(B[t].castScene,R)}let et=``,tt=new b,nt=new w;function at(t=!1){let n=h.uKeyDir.value,r=tt.copy(n);if(r.y<.45){let e=Math.hypot(r.x,r.z)||1,t=Math.sqrt(.7975)/e;r.set(r.x*t,.45,r.z*t)}let i=Math.round(n.x*1e3)+`,`+Math.round(n.y*1e3)+`,`+Math.round(n.z*1e3);if(i===et&&!t)return;let a=e.getClearColor(nt),o=e.getClearAlpha();e.setClearColor(0,1);let s=I.uShadowRect.value;Be(s,r),Re(s),We(O,r,0,1.7*P.z/s.z),Re(P),(t||!et)&&We(A,Ue,1,3.4),Ze(),et=i,e.setRenderTarget(null),e.setClearColor(a,o)}let ot=new b(-.55,.78,.42).normalize(),ct=new b(.78,.22,-.58).normalize(),lt=new r,ut=new r,dt=new b;function ft(e,t=0){lt.setFromAxisAngle(Ue,e),h.uKeyDir.value.copy(ot).applyQuaternion(lt),h.uRimDir.value.copy(ct).applyQuaternion(lt),t<0&&(ut.setFromAxisAngle(dt.set(-Math.cos(e),0,Math.sin(e)),t*.8),h.uKeyDir.value.applyQuaternion(ut),h.uRimDir.value.applyQuaternion(ut))}let pt=new d({vertexShader:fs,fragmentShader:_s,uniforms:{uColorTex:{value:null},uDepthTex:{value:null},uResolution:{value:s}},depthTest:!0,depthWrite:!0,depthFunc:1}),mt=new u,ht=new v(new j(2,2),pt);ht.frustumCulled=!1,mt.add(ht);let gt=new w;function _t(e,t,n=null){let r=B[e],i=r.fabric;i.uDye.value.set(t.dye),i.uDye2.value.set(t.dye2),i.uSheenColor.value.set(t.sheen),i.uStripe.value=t.stripe,i.uShade.value.set(...t.shade),i.uThrough.value=t.through,i.uSheenAmount.value=t.sheenAmt,r.outlineUniforms.uOutlineColor.value.set(t.outline),i.uDenier.value=t.denier,i.uPattern.value=t.pattern,i.uGloss.value=t.gloss,i.uCuffY.value=t.cuffY,i.uHasCuff.value=t.hasCuff,i.uCuffBulge.value=t.cuffPress;for(let e of r.cuffParts)e.geometry=ye(t);for(let e of r.topParts)e.geometry=xe(ye(t));for(let e of r.lowParts)e.geometry=Se(ye(t));for(let e of r.highParts)e.geometry=Ce(ye(t));Le();let a=Te(t.fade0);i.uLidC.value.set(...a.center),i.uLidR.value=a.radii,i.uCuffStyle.value=t.cuff,i.uBand.value=t.band,i.uGarter.value=t.garter,i.uToe.value=t.toe,i.uPrint.value=t.print,i.uMatWet.value.set(...t.mat),i.uMatKnit.value.set(...t.mat2),gt.set(t.secretColor),i.uSecret.value.set(gt.r,gt.g,gt.b,t.secret),t.wetDye?(gt.set(t.wetDye),i.uWetDye.value.set(gt.r,gt.g,gt.b,.85)):i.uWetDye.value.set(0,0,0,0),r.bare=!!t.bare,je(r),i.uFadeStart.value=t.fade0,i.uFadeEnd.value=t.fade1,r.bow.visible=!!t.bow&&!!n,r.bow.visible&&(r.bowU.uBowMatrix.value.fromArray(n),r.bowU.uBowColor.value.set(t.dye2))}let vt=new Map([[0,[E.material,se.material]]]),yt=Xe.studio,bt=Qe.lilac,xt=0,St=!0,Ct=e=>(vt.has(e)||vt.set(e,[S(e),re(e)]),vt.get(e));function wt(e){if(bt=typeof e==`string`?Qe[e]||$e(e):e,yt.id===0){m.uTopColor.value.set(bt.top),m.uBottomColor.value.set(bt.bottom),m.uGlowColor.value.set(bt.glow),I.uFloorColor.value.set(bt.floor),I.uShadowColor.value.set(bt.shadow);let e=rt(yt.light,bt);h.uEnvLo.value.set(...e.envLo),h.uEnvHi.value.set(...e.envHi);let[t,n,r]=it(bt),i=h.uRimColor.value.set(yt.light.rim);i.setRGB(i.r*t,i.g*n,i.b*r),h.uRoomLight.value.set(...st(bt))}}function Tt(e){let t=yt=Xe[e]||Xe.studio,n=t.light,r=t.floor;return[E.material,se.material]=Ct(t.id),h.uKeyColor.value.set(n.key),h.uRimColor.value.set(n.rim),h.uFillTop.value.set(...n.fillTop),h.uFillBottom.value.set(...n.fillBottom),h.uRoomLight.value.set(...n.room),h.uRim2Color.value.set(n.rim2),h.uRim2Dir.value.set(...n.rim2Dir).normalize(),h.uEnvLo.value.set(...n.envLo),h.uEnvHi.value.set(...n.envHi),h.uEnvAColor.value.set(...n.envA),h.uEnvADir.value.set(...n.envADir).normalize(),h.uEnvBColor.value.set(...n.envB),h.uEnvBDir.value.set(...n.envBDir).normalize(),h.uCaustic.value=n.caustic,I.uShadowColor.value.set(r.shadow),gt.set(r.mark),I.uMarkColor.value.set(gt.r,gt.g,gt.b,r.markAmt),I.uMirrorStrength.value=St?r.mirror:0,I.uPuddleLight.value=r.puddleLight===void 0?1:r.puddleLight,xt=r.mirrorFall||1.6,t.id===0&&wt(bt),t}let Et=new Map;function Dt(t,n){let r=Xe[t],i=r&&Et.get(r.id);if(i)return i;if(!r||vt.has(r.id)||!e.compileAsync)return Promise.resolve();let[a,o]=Ct(r.id),s=new u,c=new v(E.geometry,a),l=new v(se.geometry,o);c.frustumCulled=l.frustumCulled=!1,s.add(c,l);let d=e.getRenderTarget();e.setRenderTarget(he);let f=r.id,p=e.compileAsync(s,n).catch(()=>{}).finally(()=>Et.delete(f));return Et.set(f,p),e.setRenderTarget(d),p}function kt(){for(let e of B)e.gone.assume();Et.clear(),et=``,at(!0)}let jt=e=>{e.y=-e.y},Mt=[h.uKeyDir,h.uRimDir,h.uRim2Dir,h.uEnvADir,h.uEnvBDir],Nt=.5;function Pt(e,t,n=Nt){Nt=n,he.setSize(Math.max(4,Math.round(e*n)),Math.max(4,Math.round(t*n)))}function Ft(e){St=e,I.uMirrorStrength.value=e?yt.floor.mirror:0}function It(t){if(I.uMirrorStrength.value<=0||t.position.y<.03)return!1;for(let e of Mt)jt(e.value);h.uMirrorFlipY.value=-1,h.uMirrorFalloff.value=xt,ue.uCastShadowMatrix.value.multiply(me);let n=e.getClearColor(nt),r=e.getClearAlpha();e.setClearColor(0,0),e.setRenderTarget(he),e.clear(),e.render(z,t),e.setRenderTarget(null),e.setClearColor(n,r),ue.uCastShadowMatrix.value.multiply(me),h.uMirrorFlipY.value=1,h.uMirrorFalloff.value=0;for(let e of Mt)jt(e.value);return!0}return{scene:n,floor:se,legs:B,uniforms:{light:h,fabric:x,floor:I,bg:m},setScene:Tt,setBackdrop:wt,warmScene:Dt,renderMirror:It,resizeMirror:Pt,setMirror:Ft,lineWidth:pe,blank:p,get sceneNow(){return yt},get backdropNow(){return bt},viewport:s,ripples:F,setStocking:_t,setLegPose:ke,setLegOpacity:Me,setOrder:Ne,setCastPoints:Ye,aimLights:ft,bakeShadow:at,restore:kt,shadowScene:L,blit(t,n){pt.uniforms.uColorTex.value=t,pt.uniforms.uDepthTex.value=n,e.render(mt,He)}}}var Os=`
attribute float aR;
attribute float aKind;
uniform vec2 uResolution;
varying vec3 vViewNormal, vViewPos;
varying float vPixelRadius, vKind;
void main() {
  vKind = aKind;
  mat3 inst3 = mat3(instanceMatrix);
  vec4 world = modelMatrix * instanceMatrix * vec4(position, 1.0);
  vec4 viewPos = viewMatrix * world;
  vec3 nWorld = normalize(inverse(transpose(inst3)) * normal);
  vViewNormal = normalize(mat3(viewMatrix) * nWorld);
  vViewPos = viewPos.xyz;
  vPixelRadius = aR * projectionMatrix[1][1] / max(-viewPos.z, 0.01) * 0.5 * uResolution.y;
  gl_Position = projectionMatrix * viewPos;
}
`,ks=`
uniform sampler2D uSceneTex;
uniform vec2 uResolution;
uniform vec3 uLightDirView;
uniform vec3 uEnvLo, uEnvHi;
uniform vec4 uRainTint;
varying vec3 vViewNormal, vViewPos;
varying float vPixelRadius, vKind;
vec3 compressHighlights(vec3 c) {
  return mix(c, 0.82 + 0.18 * (1.0 - exp(-(c - 0.82) / 0.18)), step(0.82, c));
}
vec3 linearToSrgb(vec3 c) {
  c = max(c, 0.0);
  return mix(c * 12.92, 1.055 * pow(c, vec3(1.0 / 2.4)) - 0.055, step(vec3(0.0031308), c));
}
void main() {
  vec3 n = normalize(vViewNormal);
  vec3 v = normalize(-vViewPos);
  float ndv = clamp(dot(n, v), 0.0, 1.0);
  vec2 screenUv = gl_FragCoord.xy / uResolution;
  vec2 refrOff = -n.xy * max(vPixelRadius, 1.5) * 0.95 / uResolution;
  vec3 bg = texture2D(uSceneTex, clamp(screenUv + refrOff, vec2(0.001), vec2(0.999))).rgb;
  vec3 col = bg * vec3(0.93, 0.975, 1.0) * (1.04 + 0.30 * ndv) + vec3(0.012, 0.018, 0.03);
  vec3 refl = reflect(-v, n);
  float sky = smoothstep(0.05, 0.55, refl.y) * smoothstep(-0.9, 0.2, refl.x);
  vec3 env = mix(uEnvLo, uEnvHi, sky);
  float fres = 0.035 + 0.965 * pow(1.0 - ndv, 4.0);
  col = mix(col, env, fres * 0.8);
  float edge = smoothstep(0.45, 0.05, ndv);
  float away = smoothstep(0.35, -0.55, dot(n, uLightDirView));
  col = mix(col, col * 0.28 + vec3(0.02, 0.035, 0.07), edge * (0.30 + 0.50 * away));
  float backGlow = smoothstep(0.45, 0.92, dot(n, normalize(-uLightDirView + v * 0.8))) * smoothstep(0.15, 0.6, ndv);
  col += vec3(0.85, 0.93, 1.0) * backGlow * 0.42;
  vec3 h = normalize(uLightDirView + v);
  float ndh = max(dot(n, h), 0.0);
  col += vec3(1.0) * (smoothstep(0.968, 0.98, ndh) * 2.4 + pow(ndh, 70.0) * 0.55);
  if (vKind > 2.5 && vKind < 3.5) col = mix(col, uRainTint.rgb, uRainTint.a * (1.0 - smoothstep(0.6, 1.0, ndv) * 0.5));
  gl_FragColor = vec4(linearToSrgb(compressHighlights(col)), 1.0);
}
`,As=`
uniform vec3 uDecalLightDir;
varying vec2 vCorner, vLightOffset;
void main() {
  vCorner = position.xy;
  vec3 ax = normalize(instanceMatrix[0].xyz), ay = normalize(instanceMatrix[1].xyz), az = normalize(instanceMatrix[2].xyz);
  vec3 lightT = uDecalLightDir - az * dot(uDecalLightDir, az);
  vLightOffset = vec2(dot(lightT, ax), dot(lightT, ay));
  gl_Position = projectionMatrix * viewMatrix * modelMatrix * instanceMatrix * vec4(position, 1.0);
}
`,js=`
varying vec2 vCorner, vLightOffset;
void main() {
  vec2 p = vCorner * 1.35;
  float lightLen = length(vLightOffset);
  vec2 lightDir = lightLen > 1e-3 ? vLightOffset / lightLen : vec2(0.0, 1.0);
  float shift = 0.35 + 0.5 * lightLen;
  float shadow = 1.0 - smoothstep(0.55, 1.2, length(p + lightDir * shift));
  float caustic = 1.0 - smoothstep(0.0, 0.38, length((p + lightDir * shift * 0.62) * vec2(1.0, 1.25)));
  float alpha = shadow * 0.26;
  gl_FragColor = vec4(vec3(1.0, 0.99, 0.97) * caustic * 0.42, alpha);
}
`,Ms=`
attribute vec4 aG;
attribute vec2 aPhase;
uniform float uTime;
uniform vec2 uResolution;
varying vec2 vCorner;
varying float vSparkle;
void main() {
  vCorner = position.xy;
  vec4 viewPos = viewMatrix * vec4(aG.xyz, 1.0);
  viewPos.xyz += normalize(-viewPos.xyz) * aG.w * 0.9;
  float wave = sin(uTime * (2.2 + aPhase.x) + aPhase.x * 6.2831);
  vSparkle = smoothstep(-0.1, 1.0, wave) * aPhase.y;
  float size = clamp(aG.w * projectionMatrix[1][1] / max(-viewPos.z, 0.01) * 0.5 * uResolution.y * 2.5, 5.0, 21.0) * mix(0.55, 1.0, aPhase.y);
  vec4 clip = projectionMatrix * viewPos;
  clip.xy += position.xy * size * 2.0 / uResolution * clip.w;
  gl_Position = clip;
}
`,Ns=`
varying vec2 vCorner;
varying float vSparkle;
void main() {
  vec2 p = vCorner;
  float core = exp(-dot(p, p) * 22.0);
  float plus = exp(-abs(p.x) * 30.0) * (1.0 - smoothstep(0.0, 1.0, abs(p.y))) + exp(-abs(p.y) * 30.0) * (1.0 - smoothstep(0.0, 1.0, abs(p.x)));
  vec2 q = vec2(p.x + p.y, p.x - p.y) * 0.7071;
  float diag = exp(-abs(q.x) * 44.0) * (1.0 - smoothstep(0.0, 0.55, abs(q.y))) + exp(-abs(q.y) * 44.0) * (1.0 - smoothstep(0.0, 0.55, abs(q.x)));
  float amt = (core * 1.0 + plus * 0.6 + diag * 0.22) * vSparkle;
  gl_FragColor = vec4(vec3(0.94, 0.97, 1.0) * amt, 1.0);
}
`,Ps=9.81,Fs=.0021,Is=.003,Ls=96,Rs=.8;function zs(){return Math.sqrt(Math.log(Math.random()+1e-9)*-2)*Math.cos(Math.random()*6.2831853)}var Bs=class{constructor({surface:e,wetmap:t,mobile:n}){this.surface=e,this.wetmap=t,this.mobile=n,this.drops=[],this.beads=[],this.caps=n?{drops:[560,820],beads:[300,470],glints:6,keep:2}:{drops:[1100,1600],beads:[520,820],glints:9,keep:3},this.maxDrops=this.caps.drops[1],this.maxBeads=this.caps.beads[1],this.time=0,this.rain=!1,this.rainAcc=0,this.rainStyle=`rain`,this.rainOver={x:0,z:.04,w:.3,d:.3,rate:1},this.legWater=[{bead:1,slip:1},{bead:1,slip:1}],this.legTop=[100,100],this.legPress=[1,1],this._waterAt={bead:1,slip:1},this._shownAt=[0,0,0],this.events={impacts:0,energy:0,floor:0,ex:0,ey:0,ez:0,fx:0,fz:0},this.material=new d({vertexShader:Os,fragmentShader:ks,uniforms:{uSceneTex:{value:null},uResolution:{value:new i(1,1)},uLightDirView:{value:new b(0,1,0)},uEnvLo:{value:new b(.2,.19,.25)},uEnvHi:{value:new b(1.45,1.43,1.5)},uRainTint:{value:new l(.42,.5,.66,.42)}}});let r=(e,t)=>{let n=new O(1,e),r=new re(n,this.material,t);for(let e of[`aR`,`aKind`]){let r=new D(new Float32Array(t),1);r.setUsage(E),n.setAttribute(e,r)}return r.instanceMatrix.setUsage(E),r.count=0,r.frustumCulled=!1,r};this.beadMesh=r(n?2:3,this.maxBeads),this.dropMesh=r(n?1:2,this.maxDrops),this.setLegCount(1),this.keyWorld=new b(0,1,0),this.decalMat=new d({vertexShader:As,fragmentShader:js,uniforms:{uDecalLightDir:{value:this.keyWorld}},transparent:!0,depthWrite:!1,polygonOffset:!0,polygonOffsetFactor:-2,polygonOffsetUnits:-4,side:2,blending:5,blendEquation:100,blendSrc:201,blendDst:205}),this.decalMesh=new re(new j(2,2),this.decalMat,this.maxBeads),this.decalMesh.instanceMatrix.setUsage(E),this.decalMesh.count=0,this.decalMesh.frustumCulled=!1,this.decalMesh.renderOrder=-1,this.maxGlints=this.caps.glints,this.keepGlints=this.caps.keep;let a=new x,o=new j(2,2);a.index=o.index,a.setAttribute(`position`,o.attributes.position),this.glintPos=new D(new Float32Array(this.maxGlints*2*4),4),this.glintPhase=new D(new Float32Array(this.maxGlints*2*2),2),this.glintPos.setUsage(E),this.glintPhase.setUsage(E),a.setAttribute(`aG`,this.glintPos),a.setAttribute(`aPhase`,this.glintPhase),a.instanceCount=0,this.glintGeo=a,this.glintMat=new d({vertexShader:Ms,fragmentShader:Ns,uniforms:{uTime:{value:0},uResolution:this.material.uniforms.uResolution},transparent:!0,depthWrite:!1,blending:2}),this.glintMesh=new v(a,this.glintMat),this.glintMesh.frustumCulled=!1,this.glintMesh.renderOrder=5,this.scene=new u,this.scene.add(this.decalMesh,this.beadMesh,this.dropMesh,this.glintMesh),this.puddle=new Float32Array(9216),this.puddleBytes=new Uint8Array(9216),this.puddleTex=new M(this.puddleBytes,Ls,Ls,p,g),this.puddleTex.minFilter=this.puddleTex.magFilter=oe,this.puddleTex.needsUpdate=!0,this.puddleCenter=[0,.03],this.puddleRect=new l(this.puddleCenter[0]-Rs/2,this.puddleCenter[1]-Rs/2,Rs,Rs),this.ripples=Array.from({length:16},()=>new l(0,0,-10,0)),this.rippleIdx=0,this.puddleTimer=0}throwAt(e,t,{count:n=30,spread:r=.016,size:i=1,flight:a=.17,lift:o=.1,reach:s=.42,delay:c=.045,wait:l=0}={}){let u=[e.nx,e.ny,e.nz],d=[t.x-e.x,t.y-e.y,t.z-e.z],f=Math.hypot(...d);d=d.map(e=>e/f);let p=[e.x,e.y,e.z],m=(e,t,n)=>[0,1,2].map(r=>p[r]+(d[r]*(1-e)+u[r]*e)*t+(r===1?n:0)),h=e=>{let t=Math.hypot(e[0]-p[0],e[1]-p[1],e[2]-p[2]),n=this.surface.raycast(p[0]+u[0]*.004,p[1]+u[1]*.004,p[2]+u[2]*.004,(e[0]-p[0])/t,(e[1]-p[1])/t,(e[2]-p[2])/t,t);return n?n.t:-1},g=m(.3,s,o);if(h(g)>=0){g=m(0,s,o);let e=h(g);e>=0&&(g=m(0,Math.max(.04,e-.03),o*.3))}let _=Math.abs(u[1])<.9?[u[2],0,-u[0]]:[1,0,0],v=Math.hypot(..._);_=_.map(e=>e/v);let y=[u[1]*_[2]-u[2]*_[1],u[2]*_[0]-u[0]*_[2],u[0]*_[1]-u[1]*_[0]];for(let t=0;t<n&&!(this.drops.length>=this.maxDrops);t++){let t=zs()*r,n=zs()*r*1.15,o=e.x+_[0]*t+y[0]*n,s=e.y+_[1]*t+y[1]*n,u=e.z+_[2]*t+y[2]*n,d=this.surface.closest(o,s,u,r*2.5+.02);if(!d)continue;let f=(7e-4+Math.random()**1.9*.0038)*i,p=a*(.82+Math.random()*.4),m=g[0]+zs()*.01,h=g[1]+zs()*.01,v=g[2]+zs()*.01;this.drops.push({kind:0,t:-l-Math.random()*c,T:p,r:f,sx:m,sy:h,sz:v,x:m,y:h,z:v,vx:(d.x-m)/p,vy:(d.y-h)/p+Ps*.5*p,vz:(d.z-v)/p,tx:d.x,ty:d.y,tz:d.z,nx:d.nx,ny:d.ny,nz:d.nz,leg:d.leg,restY:d.height})}}setRain(e){this.rain=e}setLegCount(e){let t=+(e>1);this.maxDrops=this.caps.drops[t],this.maxBeads=this.caps.beads[t]}setRainStyle(e){this.rainStyle=e}setLook(e){let t=this.material.uniforms;t.uEnvLo.value.set(...e.envLo),t.uEnvHi.value.set(...e.envHi),t.uRainTint.value.set(...e.rain)}setLegWater(e,t,n=100,r=1){this.legWater[e].bead=t.bead,this.legWater[e].slip=t.slip,this.legTop[e]=n,this.legPress[e]=r}waterAt(e,t){let n=this.legWater[e],r=Dn(t,this.legTop[e]);if(r<=0)return n;let i=this._waterAt;return i.bead=n.bead+(B.bead-n.bead)*r,i.slip=n.slip+(B.slip-n.slip)*r,i}setFootprint(e,t,n,r){let i=this.rainOver;i.x=e,i.z=t,i.w=n,i.d=r,i.rate=Math.sqrt(n*r/.09)}reseat(e){let t=this.beads;for(let n=t.length-1;n>=0;n--){let r=t[n];if(r.leg!==e)continue;let i=this.surface.closest(r.x,r.y,r.z,Is+r.r);if(i&&i.leg===e){r.x=r.lx=i.x,r.y=r.ly=i.y,r.z=r.lz=i.z,r.nx=i.nx,r.ny=i.ny,r.nz=i.nz,r.restY=i.height;continue}let a=this.surface.closest(r.x,r.y,r.z,.025);a&&a.leg===e&&a.side<0?this.wetmap.stamp(a.x,a.y,a.z,r.r*1.6,.3,.2,.1,.4):this._drip(r),t[n]=t[t.length-1],t.pop()}}shakeOff(){for(let e of this.beads)e.r>8e-4&&this._drip(e);this.beads.length=0}dryAll(){this.drops.length=0,this.beads.length=0,this.puddle.fill(0),this.wetmap.clear()}_impact(e,t,n,r,i,a,o,s,c,l,u,d=0,f=0){let p=Math.hypot(o,s,c),m=o*r+s*i+c*a,h=this.events,g=p*p*l*l*l*1e6;h.impacts++,h.energy+=g,h.ex+=e*g,h.ey+=t*g,h.ez+=n*g;let _=l*(2.5+p*.55)+.0015;if(this.wetmap.stamp(e,t,n,_,.5+l*130,.95,u?1:.5,1),l>6e-4&&Math.random()<Math.min(1,this.waterAt(d,f).bead*2)*.85&&this._addBead(e,t,n,r,i,a,l*.92,d,f),u&&this.beads.length<this.maxBeads-40){let o=a,s=-r,c=Math.hypot(o,s)||1;o/=c,s/=c;let l=i*s-a*0,u=a*o-r*s,d=r*0-i*o;for(let r=0,i=this.mobile?2:3;r<i;r++){let r=zs()*_*.55,i=zs()*_*.55,a=this.surface.closest(e+o*r+l*i,t+0*r+u*i,n+s*r+d*i,_+.012);a&&this._addBead(a.x,a.y,a.z,a.nx,a.ny,a.nz,5e-4+Math.random()*8e-4,a.leg,a.height)}}if(p>1&&this.drops.length<this.maxDrops-8){let d=Math.min(u?6:2,Math.round(p*l*1200)),f=o-m*r,h=s-m*i,g=c-m*a;for(let o=0;o<d;o++){let o=zs(),s=zs(),c=zs(),u=o*r+s*i+c*a;o-=u*r,s-=u*i,c-=u*a;let d=Math.hypot(o,s,c)||1,m=p*(.18+Math.random()*.42),_=p*(.12+Math.random()*.3),v=l*(.22+Math.random()*.35);v<25e-5||this.drops.push({kind:1,t:0,r:v,x:e+r*.002,y:t+i*.002,z:n+a*.002,vx:f*.3+o/d*m+r*_,vy:h*.3+s/d*m+i*_,vz:g*.3+c/d*m+a*_})}}}_addBead(e,t,n,r,i,a,o,s=0,c=0){if(this.beads.length>=this.maxBeads){let r=null,i=.02;for(let a of this.beads){let o=Math.hypot(a.x-e,a.y-t,a.z-n);o<i&&(i=o,r=a)}r&&(r.r=Math.cbrt(r.r**3+o**3*.8))}else this.beads.push({x:e,y:t,z:n,nx:r,ny:i,nz:a,leg:s,vx:0,vy:0,vz:0,r:o,age:0,lx:e,ly:t,lz:n,wob:Math.random()*6.28,soakT:Math.random(),restY:c})}_floorHit(e,t,n,r){this.events.floor++,this.events.fx=e,this.events.fz=t;let[i,a]=this.puddleCenter,o=((e-i)/Rs+.5)*Ls,s=((t-a)/Rs+.5)*Ls,c=Math.min(.6,(n/.002)**3*.16),l=1.4+n*700;for(let e=Math.floor(s-l*2);e<=s+l*2;e++)for(let t=Math.floor(o-l*2);t<=o+l*2;t++){if(t<0||e<0||t>=Ls||e>=Ls)continue;let n=((t-o)**2+(e-s)**2)/(l*l);this.puddle[e*Ls+t]+=c*Math.exp(-n)}if((n>7e-4||Math.random()<.25)&&this.ripples[this.rippleIdx++%this.ripples.length].set(e,t,this.time,Math.min(1,.35+n*300+r*.1)),r>1.5&&n>8e-4&&this.drops.length<this.maxDrops-3)for(let r=0;r<2;r++){let r=Math.random()*6.283,i=.25+Math.random()*.5;this.drops.push({kind:1,t:0,r:n*.3,x:e,y:.002,z:t,vx:Math.cos(r)*i,vy:.6+Math.random()*.6,vz:Math.sin(r)*i})}}update(e){this.time+=e;let t=this.surface,n=this.wetmap;this.rain&&this._spawnRain(e);let r=this.drops;for(let i=r.length-1;i>=0;i--){let a=r[i],o=!1;if(a.t+=e,a.kind===0){if(a.t<0)continue;if(a.t>=a.T){let e=a.vx,t=a.vy-Ps*a.T,n=a.vz;this._impact(a.tx,a.ty,a.tz,a.nx,a.ny,a.nz,e,t,n,a.r,!0,a.leg||0,a.restY),o=!0}else a.x=a.sx+a.vx*a.t,a.y=a.sy+a.vy*a.t-Ps*.5*a.t*a.t,a.z=a.sz+a.vz*a.t}else{let r=Math.hypot(a.vx,a.vy,a.vz)*e>.006?3:1,i=e/r;for(let e=0;e<r&&!o;e++){a.vy-=Ps*i;let e=1-i*.8;if(a.vx*=e,a.vy*=e,a.vz*=e,a.x+=a.vx*i,a.y+=a.vy*i,a.z+=a.vz*i,a.y<a.r){this._floorHit(a.x,a.z,a.r,Math.hypot(a.vx,a.vy,a.vz)),o=!0;break}let r=Math.hypot(a.vx,a.vy,a.vz);if(a.t>.025&&t.inBounds(a.x,a.y,a.z,.01)){let e=t.closest(a.x,a.y,a.z,a.r+r*i+.004);e&&(e.dist<a.r||e.side<0)&&(r>1.4?this._impact(e.x,e.y,e.z,e.nx,e.ny,e.nz,a.vx,a.vy,a.vz,a.r,!1,e.leg,e.height):(n.stamp(e.x,e.y,e.z,a.r*2.2+.001,.35,.6,.2,.8),this._addBead(e.x,e.y,e.z,e.nx,e.ny,e.nz,a.r,e.leg,e.height)),o=!0)}}a.t>4&&(o=!0)}o&&(r[i]=r[r.length-1],r.pop())}this._updateBeads(e),this._updatePuddle(e)}_updateBeads(e){let t=this.surface,n=this.wetmap,r=this.beads;this.sliding=!1;for(let i=r.length-1;i>=0;i--){let a=r[i];a.age+=e;let o=!1,s=-9.81*a.ny,c=-s*a.nx,l=-9.81-s*a.ny,u=-s*a.nz,d=Math.hypot(c,l,u),f=d/Ps,p=this.waterAt(a.leg||0,a.restY),m=Fs/p.slip,h=f>.03?Math.min(2.5,Math.max(0,(a.r*Math.sqrt(f)-m)/m)):0;if(h>0){c/=d,l/=d,u/=d,a.wob+=e*(1.6+Math.random()*2.4);let t=Math.sin(a.wob)*.55+Math.sin(a.wob*2.7+a.r*4e3)*.25+(Math.random()-.5)*.6,n=a.ny*u-a.nz*l,r=a.nz*c-a.nx*u,i=a.nx*l-a.ny*c,o=Ps*.32*h;a.vx+=(c+n*t)*o*e,a.vy+=(l+r*t)*o*e,a.vz+=(u+i*t)*o*e}let g=Math.exp(-e*(h>0?6.5:30));a.vx*=g,a.vy*=g,a.vz*=g;let _=a.vx*a.nx+a.vy*a.ny+a.vz*a.nz;a.vx-=_*a.nx,a.vy-=_*a.ny,a.vz-=_*a.nz;let v=Math.hypot(a.vx,a.vy,a.vz);if(v>.55){let e=.55/v;a.vx*=e,a.vy*=e,a.vz*=e,v=.55}if(v>1e-4){v>.004&&(this.sliding=!0);let r=t.closest(a.x+a.vx*e,a.y+a.vy*e,a.z+a.vz*e,.02);if(!r)this._drip(a),o=!0;else{a.x=r.x,a.y=r.y,a.z=r.z,a.nx=r.nx,a.ny=r.ny,a.nz=r.nz,a.leg=r.leg,a.restY=r.height;let e=Math.hypot(a.x-a.lx,a.y-a.ly,a.z-a.lz);e>.0016&&(n.stamp(a.lx,a.ly,a.lz,a.r*.62,.2,.5,.08,.18,a.x,a.y,a.z),a.r-=e*.0085,a.lx=a.x,a.ly=a.y,a.lz=a.z),a.ny<-.45&&a.r>.0016&&v>.02&&(this._drip(a),o=!0)}}a.r-=e*35e-6/(p.bead*p.bead),a.soakT+=e,a.soakT>.6&&(a.soakT=0,n.stamp(a.x,a.y,a.z,a.r*1.25,.06,.05,0,.4)),a.y<a.r*.6+.0015&&(this._floorHit(a.x,a.z,a.r,.2),o=!0),a.r<45e-5&&(o=!0),o&&(r[i]=r[r.length-1],r.pop())}for(let e=0;e<r.length;e++){let t=r[e];for(let n=e+1;n<r.length;n++){let e=r[n],i=t.x-e.x,a=t.y-e.y,o=t.z-e.z,s=(t.r+e.r)*.85;if(i*i+a*a+o*o>s*s)continue;let c=t.r**3,l=e.r**3,u=c+l,d=c>=l?t:e;t.x=(t.x*c+e.x*l)/u,t.y=(t.y*c+e.y*l)/u,t.z=(t.z*c+e.z*l)/u,t.vx=(t.vx*c+e.vx*l)/u,t.vy=(t.vy*c+e.vy*l)/u,t.vz=(t.vz*c+e.vz*l)/u,t.nx=d.nx,t.ny=d.ny,t.nz=d.nz,t.r=Math.cbrt(u),t.age=Math.min(t.age,e.age)+.05,r[n]=r[r.length-1],r.pop(),n--}}}_drip(e){this.drops.length>=this.maxDrops||this.drops.push({kind:2,t:0,r:e.r*.95,x:e.x+e.nx*e.r,y:e.y+e.ny*e.r,z:e.z+e.nz*e.r,vx:e.vx,vy:e.vy-.05,vz:e.vz})}_spawnRain(e){let t=this.rainOver,n=this.rainStyle===`shower`;for(this.rainAcc+=e*(this.mobile?110:170)*(n?1.5:t.rate);this.rainAcc>1&&this.drops.length<this.maxDrops;){if(--this.rainAcc,n){let e=Math.random()*6.2832,n=Math.sqrt(Math.random()),r=.11+t.w*.5,i=.11+t.d*.5;this.drops.push({kind:3,t:0,r:7e-4+Math.random()*.001,x:t.x+Math.cos(e)*n*r,y:1.02+Math.random()*.35,z:t.z+Math.sin(e)*n*i,vx:Math.cos(e)*n*.22,vy:-4.3,vz:Math.sin(e)*n*.22});continue}let e=Math.random()<.45,r=t.x+(Math.random()-.5)*(t.w+(e?.65:0)),i=t.z+(Math.random()-.5)*(t.d+(e?.6:0));this.drops.push({kind:3,t:0,r:6e-4+Math.random()*9e-4,x:r,y:1+Math.random()*.35,z:i,vx:.1,vy:-3.8,vz:.05})}}_updatePuddle(e){if(this.puddleTimer+=e,this.puddleTimer<1/20)return;let t=this.puddleTimer;this.puddleTimer=0;let n=this.puddle,r=this.puddleBytes,i=Ls,a=Math.min(.2,t*1.5),o=!1;for(let e=1;e<95;e++)for(let r=1;r<95;r++){let o=e*i+r,s=n[o],c=n[o-1]+n[o+1]+n[o-i]+n[o+i]-s*4;n[o]=Math.max(0,s+c*a*.25-t*.012)}for(let e=0;e<n.length;e++){let t=Math.min(255,n[e]*255);r[e]=t,t>0&&(o=!0)}(o||this._pudWasWet)&&(this.puddleTex.needsUpdate=!0),this._pudWasWet=o}shownAt(e,t=this._shownAt){let n=e.leg||0,r=Tt(e.restY-this.legTop[n])*this.legPress[n];return t[0]=e.x+e.nx*r,t[1]=e.y+e.ny*r,t[2]=e.z+e.nz*r,t}sync(e,t,n,r){let i=this.material.uniforms;i.uSceneTex.value=t,i.uResolution.value.copy(n),i.uLightDirView.value.copy(r).transformDirection(e.matrixWorldInverse);let a=new ie,o=new b,s=new b,c=new b;this.keyWorld.copy(r),this.glintMat.uniforms.uTime.value=this.time;let l=0,u=this.beadMesh,d=u.geometry.attributes.aR.array,f=u.instanceMatrix.array,p=this.decalMesh.instanceMatrix.array;for(let e of this.beads){s.set(e.nx,e.ny,e.nz);let[t,n,r]=this.shownAt(e),i=Math.hypot(e.vx,e.vy,e.vz);i>.01?o.set(e.vx/i,e.vy/i,e.vz/i):(o.set(e.nx*e.ny,-1+e.ny*e.ny,e.nz*e.ny),o.lengthSq()<1e-6&&o.set(1,0,0).cross(s),o.normalize()),c.crossVectors(o,s).normalize(),o.crossVectors(s,c).normalize();let u=Math.min(1,.55+e.age*9),m=Math.min(.85,i/.14)+(i<=.01?Math.sqrt(Math.max(0,1-e.ny*e.ny))*.12:0),h=e.r*u,g=h*(1+m),_=h*.64,v=h*(1-m*.12),y=t-e.nx*h*.16+o.x*h*m*.2,b=n-e.ny*h*.16+o.y*h*m*.2,x=r-e.nz*h*.16+o.z*h*m*.2;a.set(o.x*g,s.x*_,c.x*v,y,o.y*g,s.y*_,c.y*v,b,o.z*g,s.z*_,c.z*v,x,0,0,0,1),a.toArray(f,l*16),d[l]=h;let S=h*1.35,C=S*(1+m);a.set(o.x*C,c.x*S,s.x,t+e.nx*3e-4,o.y*C,c.y*S,s.y,n+e.ny*3e-4,o.z*C,c.z*S,s.z,r+e.nz*3e-4,0,0,0,1),a.toArray(p,l*16),l++}u.count=l,u.instanceMatrix.needsUpdate=!0,u.geometry.attributes.aR.needsUpdate=!0,this.decalMesh.count=l,this.decalMesh.instanceMatrix.needsUpdate=!0;let m=e.position,h=r,g=this.beads.filter(e=>e.r>.0012&&e.age>.15&&e.nx*h.x+e.ny*h.y+e.nz*h.z>-.15);g.sort((e,t)=>t.r-e.r);let _=[0,0],v=[0,0];for(let e of g){let t=e.age<1.2?1:Math.max(0,1-(e.age-1.2)/3),n=e.leg||0,r=_[n]<this.keepGlints&&e.r>.0015?.3:0;r>t&&_[n]++,e.glow=Math.max(t,r)}let y=g.filter(e=>e.glow>.02).sort((e,t)=>t.glow*t.r-e.glow*e.r),x=this.glintPos.array,S=this.glintPhase.array,C=0;for(let e of y){let t=e.leg||0;if(v[t]>=this.maxGlints)continue;v[t]++;let n=e.r*.32,[r,i,a]=this.shownAt(e),o=r+e.nx*n,s=i+e.ny*n,c=a+e.nz*n,l=m.x-o,u=m.y-s,d=m.z-c,f=Math.hypot(l,u,d)||1,p=h.x+l/f,g=h.y+u/f,_=h.z+d/f,y=Math.hypot(p,g,_)||1;x[C*4]=o+p/y*e.r*.55,x[C*4+1]=s+g/y*e.r*.55,x[C*4+2]=c+_/y*e.r*.55,x[C*4+3]=e.r,S[C*2]=e.wob%6.2831/6.2831,S[C*2+1]=e.glow,C++}this.glintGeo.instanceCount=C,this.glintPos.needsUpdate=!0,this.glintPhase.needsUpdate=!0,l=0;let w=this.dropMesh,T=w.geometry.attributes.aR.array,E=w.instanceMatrix.array,D=w.geometry.attributes.aKind.array;for(let e of this.drops){if(e.t<0)continue;let t=e.vx,n=e.vy,r=e.vz;e.kind===0&&(n=e.vy-Ps*e.t);let i=Math.hypot(t,n,r)||1;o.set(t/i,n/i,r/i),s.set(0,1,0),Math.abs(o.y)>.95&&s.set(1,0,0),c.crossVectors(o,s).normalize(),s.crossVectors(c,o).normalize();let u=Math.min(e.kind===3?16:4.5,i*(e.kind===3?.014:.009)/e.r),d=e.r*(1+u),f=e.r*(e.kind===3?1.25:1),p=d-f;a.set(o.x*d,s.x*f,c.x*f,e.x-o.x*p,o.y*d,s.y*f,c.y*f,e.y-o.y*p,o.z*d,s.z*f,c.z*f,e.z-o.z*p,0,0,0,1),a.toArray(E,l*16),T[l]=f,D[l]=e.kind,l++}w.count=l,w.instanceMatrix.needsUpdate=!0,w.geometry.attributes.aR.needsUpdate=!0,w.geometry.attributes.aKind.needsUpdate=!0}},Vs=class{constructor(e,t,n,r,a){this.renderer=e,this.surface=n,this.size=r;let c=this.legCount=a.length,f=this.width=r*c,p=this.height=r,m=(e,t=f,n=p)=>new y(t,n,{type:ee,format:A,depthBuffer:!1,minFilter:e,magFilter:e,wrapS:P,wrapT:P});this.posRT=m(s),this.flowRT=m(oe,f/2,p/2),this.a=m(oe),this.b=m(oe),this.cam=new o(-1,1,1,-1,0,1),this.bakeShared={uBakeMode:{value:0},uBakeSize:{value:r}},this.bakeScene=new u,this.bakeMeshes=a.map((e,n)=>{let r=new v(t,new d({vertexShader:On,fragmentShader:kn,side:2,depthTest:!1,depthWrite:!1,uniforms:{...this.bakeShared,...e.rig,uBakeSlot:{value:new i(1/c,n/c)}}}));return r.frustumCulled=!1,r.matrixAutoUpdate=!1,r.userData.source=e.matrix,this.bakeScene.add(r),r});let h={value:new i(100,100)};this.updateMat=new d({vertexShader:jn,fragmentShader:Mn,depthTest:!1,depthWrite:!1,uniforms:{uWetPrev:{value:null},uPosMap:{value:this.posRT.texture},uFlowMap:{value:this.flowRT.texture},uTexel:{value:new i(1/f,1/p)},uAtlasScale:{value:new i(1/c,1)},uDt:{value:0},uDryRate:{value:En},uAbsorbRate:{value:.22},uFlowSpeed:{value:.05},uWickRate:{value:r/1024*2.2},uLegWater:{value:[new l(1,1,0,0),new l(1,1,0,0)]},uSkinWater:{value:new l(B.soak,B.wick,B.shed||0,0)},uLegTop:h}}),this.quadScene=new u;let g=new v(new j(2,2),this.updateMat);g.frustumCulled=!1,this.quadScene.add(g),this.maxStamps=768;let _=new x;_.index=new j(2,2).index,_.setAttribute(`position`,new j(2,2).attributes.position),this.attr={};for(let e of[`aRect`,`aA`,`aB`,`aAmt`]){let t=new D(new Float32Array(this.maxStamps*4),4);t.setUsage(E),_.setAttribute(e,t),this.attr[e]=t}_.instanceCount=0,this.stampGeo=_,this.stampMat=new d({vertexShader:Nn,fragmentShader:Pn,uniforms:{uPosMap:{value:this.posRT.texture},uLegTake:{value:new i(1,1)},uSkinTake:{value:B.take},uLegTop:h},depthTest:!1,depthWrite:!1,transparent:!0,blending:5,blendEquation:100,blendSrc:201,blendDst:201}),this.stampScene=new u;let b=new v(_,this.stampMat);b.frustumCulled=!1,this.stampScene.add(b),this.count=0,this.wetBound=0,this.boxes=a.map((e,t)=>{let r=1,i=1,a=0,o=0,s=n.triUV,c=t===0?0:n.legTris,l=t===0?Math.min(n.triCount,n.legTris):n.triCount;for(let e=c;e<l;e++)r=Math.min(r,s[e*4]),i=Math.min(i,s[e*4+1]),a=Math.max(a,s[e*4+2]),o=Math.max(o,s[e*4+3]);let u=Math.max(0,Math.floor(r*f)-6),d=Math.max(0,Math.floor(i*p)-6);return[u,d,Math.min(f,Math.ceil(a*f)+6)-u,Math.min(p,Math.ceil(o*p)+6)-d]}),this._rects=[],this.padU=3/f,this.padV=3/p;let S=e.getClearColor(new w),C=e.getClearAlpha();e.setClearColor(0,0);for(let t of[this.a,this.b])e.setRenderTarget(t),e.clear();e.setRenderTarget(null),e.setClearColor(S,C),this.bake()}get texture(){return this.a.texture}setLegWater(e,t,n=100){this.updateMat.uniforms.uLegWater.value[e].set(t.soak,t.wick,t.shed||0,0),this.stampMat.uniforms.uLegTake.value.setComponent(e,t.take),this.stampMat.uniforms.uLegTop.value.setComponent(e,Math.min(n,100))}bake(e=!0){let t=this.renderer;for(let e of this.bakeMeshes)e.matrix.copy(e.userData.source),e.matrixWorldNeedsUpdate=!0;let n=t.getClearColor(new w),r=t.getClearAlpha();t.setClearColor(0,0),this.bakeShared.uBakeMode.value=0,t.setRenderTarget(this.posRT),t.clear(),t.render(this.bakeScene,this.cam),e&&(this.bakeShared.uBakeMode.value=1,this.bakeShared.uBakeSize.value=this.size/2,t.setRenderTarget(this.flowRT),t.clear(),t.render(this.bakeScene,this.cam),this.bakeShared.uBakeSize.value=this.size),t.setRenderTarget(null),t.setClearColor(n,r)}stamp(e,t,n,r,i,a,o=0,s=1,c=e,l=t,u=n){this.wetBound=Math.min(3.4,this.wetBound+i*1.5+a+.2);let d=(e+c)/2,f=(t+l)/2,p=(n+u)/2,m=r*1.4+Math.hypot(c-e,l-t,u-n)/2,h=this.surface.uvRects(d,f,p,m,this._rects),g=Math.random()*100;for(let d of h){if(this.count>=this.maxStamps)return;let f=this.count++*4;this.attr.aRect.array.set([d[0]-this.padU,d[1]-this.padV,d[2]+this.padU,d[3]+this.padV],f),this.attr.aA.array.set([e,t,n,r],f),this.attr.aB.array.set([c,l,u,s],f),this.attr.aAmt.array.set([i,a,o,g],f)}}update(e){let t=this.renderer;if(this.wetBound<=0&&this.count===0)return;this.wetBound-=this.updateMat.uniforms.uDryRate.value*e,this.updateMat.uniforms.uWetPrev.value=this.a.texture,this.updateMat.uniforms.uDt.value=e;let n=this.surface.active>this.surface.legTris?this.legCount:1;this.b.scissorTest=!0;for(let e=0;e<n;e++)this.b.scissor.set(...this.boxes[e]),t.setRenderTarget(this.b),t.render(this.quadScene,this.cam);if(this.b.scissorTest=!1,t.setRenderTarget(this.b),this.count>0){for(let e of Object.values(this.attr))e.needsUpdate=!0,e.clearUpdateRanges(),e.addUpdateRange(0,this.count*4);this.stampGeo.instanceCount=this.count,t.render(this.stampScene,this.cam),this.count=0}t.setRenderTarget(null),[this.a,this.b]=[this.b,this.a]}restore(){this.clear(),this.bake()}clear(){this.wetBound=0;let e=this.renderer,t=e.getClearColor(new w),n=e.getClearAlpha();e.setClearColor(0,0);for(let t of[this.a,this.b])e.setRenderTarget(t),e.clear();e.setRenderTarget(null),e.setClearColor(t,n),this.count=0}};async function Hs(){let e=performance.now();V.legModel=await qa(ze,{levels:2}),performance.now()-e,V.stage=Ds(V.renderer,V.legModel),V.rig=new ts(V.legModel.collision,V.stage,V.legModel.forefootCollision),V.surface=V.rig.surface,V.wetmap=new Vs(V.renderer,V.legModel.stockingLow,V.surface,V.isMobile?1024:2048,V.stage.legs),V.water=new Bs({surface:V.surface,wetmap:V.wetmap,mobile:V.isMobile}),ht(),V.stage.uniforms.floor.uPuddleTex.value=V.water.puddleTex,V.stage.uniforms.floor.uRipples.value=V.water.ripples,Fn(),new ResizeObserver(Fn).observe(V.canvas),vn(),ir(),addEventListener(`resize`,ir),addEventListener(`resize`,()=>Rn(1)),document.addEventListener(`visibilitychange`,()=>Rn(1.5));let t=un(location.hash);t&&Vt(t);let n=null,r=()=>{let e=un(location.hash);e&&Vt(e)};addEventListener(`popstate`,()=>{n=location.hash,r()}),addEventListener(`hashchange`,()=>{let e=n===location.hash;n=null,e||r()}),requestAnimationFrame(Hn),setTimeout(()=>document.body.classList.add(`ready`),120)}function Us(){V.canvas=Re(`#view`),V.isMobile=matchMedia(`(pointer: coarse)`).matches||Math.min(screen.width,screen.height)<600,V.reducedMotionQuery=matchMedia(`(prefers-reduced-motion: reduce)`),V.renderer=new F({canvas:V.canvas,antialias:!0,alpha:!1,powerPreference:`high-performance`}),V.canvas.addEventListener(`webglcontextrestored`,Vn),V.renderer.autoClear=!1,V.renderer.setClearColor(15920883,1),V.camera=new m(30,1,.02,12),V.sound=new qi,V.wideQuery=matchMedia(`(min-aspect-ratio: 1/1) and (min-width: 600px)`),V.roomyQuery=matchMedia(`(min-width: 1000px) and (min-height: 600px)`),V.finePointerQuery=matchMedia(`(hover: hover) and (pointer: fine)`),V.sceneTarget=Wn(1,1),V.thumbCamera=new m(30,Gn.w/Gn.h,.02,12),V.lastTime=performance.now(),Hs().catch(e=>{console.error(e),z.set({bootError:e instanceof Error?e.message:String(e)})})}var Ws=!1;function Gs(){let e=Lr();return(0,L.useEffect)(()=>{Ws||(Ws=!0,Us())},[]),(0,Z.jsx)(`canvas`,{id:`view`,className:`fixed inset-0 block h-dvh w-screen touch-none opacity-0 transition-opacity duration-900 ease-[ease] motion-reduce:[transition:none] ready:opacity-100 scene-out:opacity-0 motion-safe:scene-out:duration-200 motion-safe:scene-in:duration-400`,"aria-label":e(`viewport.label`)})}function Ks(){let e=Lr();return(0,Z.jsxs)(`div`,{id:`zoombar`,className:`invisible fixed top-1/2 right-(--gutter-r) grid [transform:translate(12px,-50%)] gap-2.5 opacity-0 [transition:opacity_0.25s,transform_0.25s,visibility_0s_0.25s] motion-reduce:[transition:none] view-mode:visible view-mode:[transform:translateY(-50%)] view-mode:opacity-100 view-mode:[transition:opacity_0.25s,transform_0.25s] wide:right-auto wide:left-[calc(var(--inset-l,104px)+2px)]`,children:[(0,Z.jsx)(Wr,{id:`zoomIn`,"aria-label":e(`zoom.in`),onClick:Y.zoomIn,children:`+`}),(0,Z.jsx)(Wr,{id:`zoomOut`,"aria-label":e(`zoom.out`),onClick:Y.zoomOut,children:`-`}),(0,Z.jsx)(Wr,{small:!0,id:`viewReset`,onClick:Y.resetView,children:e(`zoom.reset`)})]})}function qs(){let e=X(z,e=>e.locale);return(0,L.useEffect)(()=>{document.documentElement.lang=e,Y.relayout()},[e]),(0,Z.jsxs)(Z.Fragment,{children:[(0,Z.jsx)(Gs,{}),(0,Z.jsx)(zr,{}),(0,Z.jsx)(Kr,{}),(0,Z.jsx)(Rr,{}),(0,Z.jsx)(Qr,{}),(0,Z.jsx)($r,{}),(0,Z.jsx)(Ks,{}),(0,Z.jsx)(Ui,{}),(0,Z.jsx)(Zr,{}),(0,Z.jsx)(ti,{}),(0,Z.jsx)(Ur,{})]})}z.set({locale:de(fe())}),(0,ce.createRoot)(document.getElementById(`root`)).render((0,Z.jsx)(L.StrictMode,{children:(0,Z.jsx)(qs,{})}));