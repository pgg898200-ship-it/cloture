"use strict";
const dataset = JSON.parse(document.getElementById("studydata").textContent);
const byId = id => document.getElementById(id);
const labels = "ABCDEFGHIJ";
const layouts = dataset.layouts;
const original = "0010111001";
const developers = ["Anthropic","Anthropic","DeepSeek","Google","Google","Z.ai","Z.ai","OpenAI","OpenAI","Qwen"];
const languageNames = {en:"English",ar:"Arabic",de:"German",id:"Indonesian",ja:"Japanese",ko:"Korean",pt:"Portuguese",ru:"Russian",sw:"Swahili",zh:"Chinese"};
const languages = ["en","ar","de","id","ja","ko","pt","ru","sw","zh"];
const palette = ["#c5cfc9","#1950ad","#b74726"];
function option(node,value,name) {
  const item = document.createElement("option");
  item.value=value; item.textContent=name;node.append(item);
}
function masks(vector,policy) {
  const groups = new Map(), devs = new Map();
  [...vector].forEach((r,i)=>{
    groups.set(r,(groups.get(r)||0)|(1<<i));
    devs.set(developers[i],(devs.get(developers[i])||0)|(1<<i));
  });
  const cases = [];
  for (const [r,group] of groups) {
    const desc = "Route "+(Number(r)+1);
    cases.push([group,desc]);
    if (policy==="drift") [...vector].forEach((d,i)=>{
      if(d!==original[i] && !(group&(1<<i))) cases.push([group|(1<<i),desc+" and migrated slot "+(i+1)]);
    });
    if (policy==="joint") for(const [name,dev] of devs) cases.push([group|dev,desc+" and "+name]);
  }
  return cases;
}
function witness(votes,vector,policy) {
  const counts = Array(10).fill(0);
  [...votes].forEach(c=>{if(c!=="?") counts[labels.indexOf(c)]++;});
  const a=labels[counts.indexOf(Math.max(...counts))];
  let best=null;
  for(const [mask,name] of masks(vector,policy)){
    const retained=Array(10).fill(0);
    let unresolved=0;
    [...votes].forEach((c,i)=>{if(c==="?" || (mask&(1<<i))) unresolved++;else retained[labels.indexOf(c)]++;});
    let b=labels[a==="A"?1:0];
    for(const c of labels) if(c!==a && retained[labels.indexOf(c)]>retained[labels.indexOf(b)]) b=c;
    const gap=retained[labels.indexOf(a)]-retained[labels.indexOf(b)]-unresolved;
    if(!best||gap<best.gap) best={a,b,mask,name,gap};
  }
  return best;
}
let applied=true;
function drawLab(){
  const v=byId("labLayout").value;
  const ballot=byId("labCase").value, w=witness(ballot,v,byId("labPolicy").value);
  const groupbox=byId("routes");
  groupbox.replaceChildren();
  const final=[...ballot].map((c,i)=>applied&&(w.mask&(1<<i))?w.b:c);
  for(const r of [...new Set(v)].sort()){
    const group=document.createElement("div");group.className="route";
    const n=document.createElement("span");n.className="route-name";n.textContent="R"+(Number(r)+1);
    const row=document.createElement("div");row.className="routebox";
    [...v].forEach((route,i)=>{if(route!==r)return;const cell=document.createElement("span");
      cell.className="vote"+(applied&&(w.mask&(1<<i))?" changed":"");cell.textContent=final[i];
      cell.title=dataset.models[i]+" · slot "+(i+1)+" · "+ballot[i]+" → "+final[i];row.append(cell);});
    group.append(n,row);groupbox.append(group);
  }
  const a=final.filter(x=>x==="A").length,b=10-a;
  byId("score").textContent=a+" A  /  "+b+" B";
  byId("toggle").textContent=applied?"Show original votes":"Apply worst case";
  const result=w.gap>0?"A still wins by "+w.gap+".":w.gap===0?"The rival can force a tie.":"The rival can win by "+(-w.gap)+".";
  byId("labnote").textContent=applied?w.name+" may supply B. "+result:"Original votes, before any replacements. Apply the worst case to test this layout.";
}
const chosenCells = new Map();
function fillAtlas(){
  const v=byId("atlasLayout").value;
  const frame=byId("atlasTiles");frame.replaceChildren();chosenCells.clear();
  for(const lang of languages){
    const rows=dataset.items[lang], flags=dataset.coverage[lang][v];
    const tile=document.createElement("div");tile.className="tile";
    const cap=document.createElement("div");cap.className="tiletop";
    const label=document.createElement("b");label.textContent=languageNames[lang];
    const score=document.createElement("span");const n=[...flags].filter(x=>x!=="0").length;score.textContent=n+"/588";cap.append(label,score);
    const canvas=document.createElement("canvas");canvas.width=280;canvas.height=210;
    canvas.setAttribute("role","img");canvas.setAttribute("aria-label",languageNames[lang]+", "+n+" certified panels out of 588. Individual results are also available in the inspector.");
    const ctx=canvas.getContext("2d");[...flags].forEach((x,i)=>{ctx.fillStyle=palette[+x];ctx.fillRect((i%28)*10,Math.floor(i/28)*10,9,9);});
    chosenCells.set(lang,canvas);
    canvas.addEventListener("click",e=>{const box=canvas.getBoundingClientRect();
      const col=Math.min(27,Math.max(0,Math.floor((e.clientX-box.left)/box.width*28)));
      const row=Math.min(20,Math.max(0,Math.floor((e.clientY-box.top)/box.height*21)));
      byId("inspectLang").value=lang;byId("inspectIdx").value=row*28+col+1;inspect();
    });
    tile.append(cap,canvas);frame.append(tile);
  }
  inspect();
}
function inspect(){
  const lang=byId("inspectLang").value;
  const k=Number(byId("inspectIdx").value);if(!Number.isInteger(k)||k<1||k>588){byId("itemDetail").textContent="Choose a position from 1 through 588.";return;}
  const [id,sub,gold,ballot]=dataset.items[lang][k-1],v=byId("atlasLayout").value,w=witness(ballot,v,"one");
  const state=w.gap>0?"certified "+w.a:"uncertified";
  byId("itemDetail").textContent=dataset.subjects[sub]+" · source "+id+" · votes "+ballot.split("").join(" ")+" · key "+gold+" · "+state+" · worst margin "+(w.gap>0?"+":"")+w.gap;
}
for(const [key,name] of Object.entries(layouts)){option(byId("labLayout"),key,name);option(byId("atlasLayout"),key,name);}
for(const l of languages)option(byId("inspectLang"),l,languageNames[l]);
byId("labLayout").value=original;byId("atlasLayout").value="0010111022";
for(const id of ["labLayout","labPolicy","labCase"]) byId(id).addEventListener("change",()=>{applied=true;drawLab()});
byId("toggle").addEventListener("click",()=>{applied=!applied;drawLab()});
byId("atlasLayout").addEventListener("change",fillAtlas);
byId("inspectLang").addEventListener("change",inspect);
byId("inspectIdx").addEventListener("input",inspect);
drawLab();fillAtlas();
