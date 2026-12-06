"use strict";
/* Inline in each portable atlas; creates accessible SVG from measured series. */
function tag(name, text, className) {
 const n = document.createElement(name);
 if (text !== undefined) n.textContent = text;
 if (className) n.className = className;
 return n;
}
function svgNode(kind, attrs, text) {
 const n=document.createElementNS("http://www.w3.org/2000/svg", kind);
 Object.entries(attrs).forEach(([k,v])=>n.setAttribute(k,v));
 if(text!==undefined)n.textContent=text;
 return n;
}

function series(label, points, i){return {label,points,color:colors[i%colors.length],dash:["","6 3","2 3","7 2 2 2"][i%4]};}
function chart(id,title,caption,lines,xlab,ylab,options={}){
 get("title"+id).textContent=title;get("caption"+id).textContent=caption;
 const host=get("plot"+id);host.replaceChildren();const pts=lines.flatMap(l=>l.points).filter(([x,y])=>Number.isFinite(x)&&Number.isFinite(y));
 if(!pts.length){host.append(tag("p","This cut has no resolved training axis.","empty"));return;}
 const w=Math.max(250,Math.min(665,host.clientWidth)),h=Math.max(190,Math.min(275,Math.round(.56*w)));
 const left=62,right=13,top=12,bottom=46;
 const xx=pts.map(p=>p[0]),yy=pts.map(p=>p[1]);let xmin=options.xmin??Math.min(...xx),xmax=options.xmax??Math.max(...xx);
 let ymin=options.min??Math.min(0,...yy),ymax=options.max??Math.max(0,...yy);
 if(ymax-ymin<1e-10){ymax=ymin+1;}
 if(xmax===xmin){xmax=xmin+1;}
 const fx=x=>left+(x-xmin)/(xmax-xmin)*(w-left-right),fy=y=>h-bottom-(y-ymin)/(ymax-ymin)*(h-top-bottom);
 const svg=svgNode("svg",{viewBox:"0 0 "+w+" "+h,role:"img","aria-label":title});
 svg.append(svgNode("title",{},title),svgNode("desc",{},caption));
 for(let j=0;j<5;j++){const y=ymin+(ymax-ymin)*j/4;svg.append(svgNode("line",{x1:left,x2:w-right,y1:fy(y),y2:fy(y),class:"guide"}),svgNode("text",{x:left-6,y:fy(y)+4,"text-anchor":"end",class:"axis"},Math.abs(y)<.001&&y!==0?y.toExponential(1):Number(y.toPrecision(3))));}
 const xt=options.ticks??Array.from({length:5},(_,i)=>xmin+(xmax-xmin)*i/4);
 const labelStride=options.sparseTicks && w<400 ? Math.ceil(xt.length / 5) : 1;
 xt.forEach((x,i)=>{
   if(i && i!==xt.length-1 && (i%labelStride || (labelStride>1 && i>xt.length-1-labelStride)))return;
   svg.append(svgNode("text",{x:fx(x),y:h-bottom+17,"text-anchor":i===0?"start":(i===xt.length-1?"end":"middle"),class:"axis"},options.tickLabels?.[i]??Number(x.toPrecision(3))));
 });
 if(options.marker!=null)svg.append(svgNode("line",{x1:fx(options.marker),x2:fx(options.marker),y1:top,y2:h-bottom,stroke:"#8a9994","stroke-dasharray":"2 3"}));
 svg.append(svgNode("text",{x:(w+left-right)/2,y:h-4,"text-anchor":"middle",class:"axislabel"},xlab),svgNode("text",{transform:"translate(14,"+(h-bottom+top)/2+") rotate(-90)","text-anchor":"middle",class:"axislabel"},ylab));
 const key=tag("div",undefined,"key");
 lines.forEach(l=>{
   let d="",cont=false;
   for(const [x,y] of l.points){if(y==null||!Number.isFinite(y)){cont=false;continue;} d+=(cont?" L":" M")+fx(x)+" "+fy(y);cont=true;}
   if(!l.pointsOnly)svg.append(svgNode("path",{d,stroke:l.color,"stroke-width":2.3,"stroke-dasharray":l.dash,fill:"none"}));
   if(l.points.length<=10) l.points.filter(p=>Number.isFinite(p[1])).forEach(([x,y])=>svg.append(svgNode("circle",{cx:fx(x),cy:fy(y),r:2.8,fill:l.color})));
   const label=tag("span"),sw=tag("i");sw.style.borderTop="3px "+(l.dash?"dashed":"solid")+" "+l.color;label.append(sw,document.createTextNode(l.label));key.append(label);
 });host.append(svg,key);
}
