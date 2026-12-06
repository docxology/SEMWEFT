/* Terminal KDE diagnostics; model, word and origin selectors are shared with the angle view. */
const planar = data.planar;
const widthPicker = byId("planarWidth");
select("planarWidth",planar.widths.map((h,i)=>[i,h+" SD"]));
widthPicker.value=String(planar.widths.indexOf(planar.primary));

function planarSelection(){
  const model=byId("model").value,word=byId("word").value,cell=+byId("cell").value;
  const panel=planar.models[model][word][cell],width=+widthPicker.value;
  return {model,word,panel,width,h:planar.widths[width],fit:panel.terminal[width]};
}

function planarDensity(points,x,y,h){
  let sum=0;
  for(const [px,py] of points)sum+=Math.exp(-((x-px)**2+(y-py)**2)/(2*h*h));
  return sum/(points.length*2*Math.PI*h*h);
}

function planarDraw(){
  const {word,panel,fit,h}=planarSelection(),pts=panel.points;
  const canvas=byId("planarMap"),g=canvas.getContext("2d"),size=276,left=66,top=14;
  const xs=pts.map(p=>p[0]),ys=pts.map(p=>p[1]);
  const cx=(Math.min(...xs)+Math.max(...xs))/2,cy=(Math.min(...ys)+Math.max(...ys))/2;
  const span=Math.max(Math.max(...xs)-Math.min(...xs),Math.max(...ys)-Math.min(...ys))+2*h;
  const px=x=>left+size*(.5+(x-cx)/span),py=y=>top+size*(.5-(y-cy)/span);
  const peak=Math.max(...fit.modes.map(r=>r.density));
  const grid=document.createElement("canvas");grid.width=grid.height=111;
  const target=grid.getContext("2d"),im=target.createImageData(grid.width,grid.height);
  for(let i=0;i<grid.height;i++)for(let j=0;j<grid.width;j++){
    const x=cx+span*((j+.5)/grid.width-.5),y=cy+span*(.5-(i+.5)/grid.height);
    const v=Math.min(1,planarDensity(pts,x,y,h)/peak),k=4*(i*grid.width+j);
    im.data[k]=249-184*v;im.data[k+1]=246-158*v;im.data[k+2]=233-116*v;im.data[k+3]=255;
  }
  target.putImageData(im,0,0);g.clearRect(0,0,canvas.width,canvas.height);
  g.drawImage(grid,left,top,size,size);g.strokeStyle="#6c7f7d";g.strokeRect(left,top,size,size);
  g.font="13px system-ui";g.fillStyle="#243a39";g.textAlign="center";
  for(const t of [-.45,0,.45]){
    const x=cx+t*span,y=cy+t*span;
    g.fillText(x.toFixed(1),px(x),top+size+18);
    g.textAlign="right";g.fillText(y.toFixed(1),left-7,py(y)+4);g.textAlign="center";
  }
  g.fillText("PC1 / calibration SD",left+size/2,top+size+40);
  g.save();g.translate(15,top+size/2);g.rotate(-Math.PI/2);g.fillText("PC2 / calibration SD",0,0);g.restore();
  pts.forEach(([x,y],i)=>{
    const u=px(x),v=py(y);g.fillStyle=i%2?"#b14618":"#007d70";g.strokeStyle="#fff";g.lineWidth=1.25;
    g.beginPath();
    if(i%2){g.moveTo(u,v-5.5);g.lineTo(u+5.5,v+4);g.lineTo(u-5.5,v+4);g.closePath()}
    else g.arc(u,v,4.5,0,2*Math.PI);
    g.fill();g.stroke();
  });
  fit.modes.forEach(({xy:[x,y]},i)=>{
    const u=px(x),v=py(y);
    for(const [stroke,lw] of [["white",4],["#492146",2]]){
      line(g,u-5,v-5,u+5,v+5,stroke,lw);line(g,u-5,v+5,u+5,v-5,stroke,lw);
    }
    g.font="bold 12px system-ui";g.strokeStyle="white";g.lineWidth=3;g.strokeText(i+1,u+9,v-5);
    g.fillStyle="#322d38";g.fillText(i+1,u+9,v-5);
  });
  byId("planarKey").textContent="Circles: "+data.senses[word][0]+". Triangles: "+data.senses[word][1]+
    ". Numbered crosses mark numerical maxima. Shading runs from zero to "+peak.toFixed(3)+" per squared calibration SD.";
  byId("planarSummary").textContent=fit.modes.length+" strict numerical maxima. Distinct-sense pair: "+
    (fit.sense_matched_pair?"pass":"fail")+". Assigned prefixes: "+fit.assignment.filter(i=>i>=0).length+" / "+pts.length+".";
  const table=byId("planarModes");
  table.replaceChildren(...fit.modes.map((m,i)=>{
    const tr=document.createElement("tr");
    for(const val of [i+1,m.xy[0].toFixed(2),m.xy[1].toFixed(2),m.density.toFixed(3),...fit.occupancy[i]]){
      const el=document.createElement("td");el.textContent=val;tr.append(el);
    }
    return tr;
  }));
  const count=panel.omissions.filter(o=>o.matched).length;
  byId("planarOmit").textContent="At the primary width of "+planar.primary+" SD, "+count+" / "+panel.omissions.length+
    " joint format–clue omissions retained a sense-matched pair.";
}
for(const id of ["model","word","cell","planarWidth"])byId(id).addEventListener("input",planarDraw);
byId("planarDownload").onclick=()=>{
  const {model,word,panel,fit,h}=planarSelection();
  const rows=["model,word,format_origin,clue_origin,bandwidth_sd,mode,pc1_sd,pc2_sd,density_per_sd2,log_hessian_min,log_hessian_max,first_sense,second_sense"];
  fit.modes.forEach((m,i)=>rows.push([model,word,panel.format_origin,panel.clue_origin,h,i+1,...m.xy,m.density,...m.log_curvature,...fit.occupancy[i]].join(",")));
  const link=document.createElement("a"),url=URL.createObjectURL(new Blob([rows.join("\n")+"\n"],{type:"text/csv"}));
  link.href=url;link.download="semweft-planar-modes.csv";link.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
};
planarDraw();
