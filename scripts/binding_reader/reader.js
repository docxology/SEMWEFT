"use strict";
const byId = id => document.getElementById(id);
const data = JSON.parse(byId("ledger").textContent);
const rows = Object.entries(data.values);
const node = (tag,text) => { const element=document.createElement(tag); element.textContent=text; return element; };
for (const key of Object.keys(data.providers)) byId("provider").add(new Option(key,key));
for (const path of data.source_files) byId("source").add(new Option(path.replace(/^(?:docs\/)?manuscript\//,""),path));
const params=new URLSearchParams(location.hash.slice(1));
let chosen=params.get("key"), limit=30;
function detail(key) {
  const record=data.values[key], parent=byId("detail");
  parent.replaceChildren();
  if (!record) { parent.append(node("p","No matching variable.")); return; }
  const provider=data.providers[record.provider];
  parent.append(node("h2",key),node("pre",record.value),node("h3","How this value is computed"),
                node("code",provider.function),node("h3","Where it appears"));
  const list=document.createElement("ul"), locations=new Map();
  for (const spot of record.occurrences) {
    if (!locations.has(spot.path)) locations.set(spot.path,[]);
    locations.get(spot.path).push(spot.line+":"+spot.column);
  }
  for (const [path,sites] of locations) {
    const item=node("li","");
    const page=/^(?:docs\/)?manuscript\/(\d[^/]*)\.md$/.exec(path);
    if (page) {
      const a=node("a",page[1]+".md");a.href="../manuscript__"+page[1]+".html";item.append(a);
    } else {item.textContent=path;}
    item.append(document.createTextNode(" · "+sites.join(", ")));list.append(item);
  }
  parent.append(list,node("p","Locations give the source line and column. The provider may read several records to compute its published values."));
  for (const [tag,files] of [["Provider inputs",provider.inputs],["Implementation",provider.implementation]]) {
    const box=node("details",""), entries=node("ul","");box.append(node("summary",tag+" ("+files.length+")"));
    for (const name of files) {const item=node("li",name);const hash=node("code",data.inputs[name]);hash.className="hash";item.append(hash);entries.append(item);}
    box.append(entries);parent.append(box);
  }
}
function update(onlySelect=false) {
  const query=byId("query").value.trim().toLowerCase(), prov=byId("provider").value, src=byId("source").value;
  const hits=rows.filter(([key,row])=>{
    const matches = !query || [key,row.value,row.provider,...row.occurrences.map(o=>o.path),...data.providers[row.provider].inputs]
      .some(x=>x.toLowerCase().includes(query));
    return matches && (!prov || row.provider===prov) && (!src || row.occurrences.some(o=>o.path===src));
  });
  if (!hits.some(([key])=>key===chosen)) chosen=hits[0]?.[0];
  const items=byId("matches");items.replaceChildren();
  for (const [key] of hits.slice(0,limit)) {
    const button=node("button",key),li=node("li","");button.type="button";button.setAttribute("aria-pressed",String(key===chosen));
    button.onclick=()=>{chosen=key;update(true);};
    li.append(button);items.append(li);
  }
  detail(chosen);byId("count").textContent=hits.length+" of "+rows.length+" variables match.";
  byId("more").hidden=limit>=hits.length;
  const hash=new URLSearchParams();
  if (chosen) hash.set("key",chosen);
  if (query) hash.set("q",byId("query").value.trim());
  if (prov) hash.set("provider",prov);if(src) hash.set("source",src);
  history.replaceState(null,"","#"+hash);
  if(onlySelect) document.querySelector('#matches [aria-pressed="true"]')?.focus();
}
byId("query").value=params.get("q")||"";
for(const id of ["provider","source"]) if(params.has(id)) byId(id).value=params.get(id);
for(const key of ["query","provider","source"]) byId(key).addEventListener("input",()=>{limit=30;update();});
byId("more").onclick=()=>{limit+=30;update();};
if(chosen && !byId("query").value && !byId("provider").value && !byId("source").value) byId("query").value=chosen;
update();
