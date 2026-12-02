"use strict";

(() => {
  const ns = "http://www.w3.org/2000/svg";
  const canvas = document.getElementById("method-canvas");
  const film = document.getElementById("method-film");
  const decisions = paperData.decisions;
  const moves = ["Up", "Right", "Down", "Left"];
  const colors = {
    ink: "#283e47", edge: "#a7b6b9", violet: "#746fc2", lilac: "#dfdef7",
    sand: "#d1a37e", peach: "#f3e2cf", teal: "#507e72", mint: "#dcebe2",
    berry: "#af647e", rose: "#f1dee4", pale: "#f7f8f5", white: "#fffefa"
  };

  const row = (id) => decisions[id - 1];
  const average = (values) => values.reduce((sum, v) => sum + v, 0) / values.length;
  const printed = (n) => n.toFixed(3);
  const clip = (value, lo = 0, hi = 1) => Math.max(lo, Math.min(hi, value));
  function phase(time, start, end) {
    const t = clip((time - start) / (end - start));
    return t * t * (3 - 2 * t);
  }
  function mix(a, b, amount) { return a + (b - a) * amount; }

  // The subset has identical frames within each action/time bin. The five-slot
  // allocation and row IDs below are from the paper's balanced selector, seed 0.
  const groups = [
    {name: "G₁", ids: [1, 3], picked: [1, 3]},
    {name: "G₂", ids: [6, 7, 8, 9, 10], picked: [8]},
    {name: "G₃", ids: [11, 12, 13, 14], picked: [12, 13]}
  ].map((group) => {
    const first = group.ids[0];
    const mean = average(group.ids.map((id) => row(id).target));
    const meanQ = average(group.ids.map((id) => row(id).recordedQ));
    return {...group, mean, meanQ, bias: Math.abs(mean - meanQ),
      frame: row(first).frame, action: moves[row(first).action], bin: Math.floor((50 - first) / 5)};
  });

  function svg(parent, tag, attrs = {}, text) {
    const node = document.createElementNS(ns, tag);
    for (const [name, value] of Object.entries(attrs)) node.setAttribute(name, value);
    if (text !== undefined) node.textContent = text;
    parent.append(node);
    return node;
  }
  function box(parent, x, y, width, height, fill, stroke = "none", radius = 4) {
    return svg(parent, "rect", {x, y, width, height, rx: radius, fill, stroke, "stroke-width": 1.2});
  }
  function label(parent, x, y, words, kind = "sv-detail", anchor = "start") {
    return svg(parent, "text", {x, y, class: kind, "text-anchor": anchor}, words);
  }
  function dot(parent, cx, cy, radius, fill, stroke = "none") {
    return svg(parent, "circle", {cx, cy, r: radius, fill, stroke, "stroke-width": 1.5});
  }
  function path(parent, d, kind = "sv-wire") {
    return svg(parent, "path", {d, class: kind});
  }
  function imageTile(parent, x, y, size, frame) {
    box(parent, x-3, y-3, size+6, size+6, colors.white, colors.edge, 3);
    return svg(parent, "image", {href: "./assets/decisions/" + frame + ".png", x, y, width: size, height: size});
  }
  function nodeBlock(parent, x, y, title, isEncoder) {
    const g = svg(parent, "g", {transform: "translate(" + x + " " + y + ")"});
    box(g, -73, -31, 146, 62, isEncoder ? "#e9e8fa" : colors.peach, isEncoder ? colors.violet : "#a77c61", 8);
    label(g, 0, -1, title, "sv-node-title" + (isEncoder ? "" : " earth"), "middle");
    label(g, 0, 18, isEncoder ? "Frozen visual encoder" : "Frozen regressor", "sv-small", "middle");
    return g;
  }
  function featureGlyph(parent, x, y, width = 7, count = 5) {
    for (let i = 0; i < count; i++) {
      box(parent, x + i * (width + 2), y, width, 15, colors.lilac, "none", 2);
      const h = [7, 10, 5, 11, 8][i % 5];
      box(parent, x + i * (width + 2) + 1.5, y + 13-h, width-3, h, colors.violet, "none", 1);
    }
  }
  function token(parent, id, width = 28, height = 23) {
    const g = svg(parent, "g", {"data-row": id});
    box(g, -width/2, -height/2, width, height, "#e6e4f7", "#a7a3cf", 4);
    label(g, 0, 4, String(id), "sv-token", "middle");
    return g;
  }
  function place(node, x, y) { node.setAttribute("transform", "translate(" + x.toFixed(2) + " " + y.toFixed(2) + ")"); }
  function opacity(node, alpha) { node.setAttribute("opacity", clip(alpha).toFixed(3)); }

  // A scene owns static SVG nodes and a reversible frame function. Seeking,
  // pausing and reduced-motion views all use exactly the same diagrams.
  class Scene {
    constructor(compact) {
      this.compact = compact;
      this.width = compact ? 350 : 880;
      this.height = compact ? 324 : 245;
      this.frames = [];
      this.base = svg(canvas, "g", {"data-layer": "apparatus"});
      this.moving = svg(canvas, "g", {"data-layer": "moving-rows"});
    }
    frame(fn) { this.frames.push(fn); }
    draw(t) { for (const f of this.frames) f(t); }
    // A visible packet follows the very same curve drawn between its two ports.
    packet(d, start, end, color, size = 5) {
      const wire = path(this.base, d);
      const packet = box(this.moving, -size, -size/1.4, size*2, size*1.4, color, colors.white, 2);
      const length = wire.getTotalLength();
      this.frame((time) => {
        const u = clip((time-start)/(end-start));
        opacity(packet, Math.min(u*12, (1-u)*12));
        if (u > 0 && u < 1) {
          const point = wire.getPointAtLength(length * u);
          place(packet, point.x, point.y);
        }
      });
    }
  }

  function encode(s) {
    const m = s.compact, g = s.base;
    const ox = m ? 64 : 91, oy = m ? 63 : 120, side = m ? 55 : 81;
    const ex = m ? 239 : 325, ey = m ? 65 : 121;
    const rowX = m ? 24 : 504, rowY = m ? 172 : 78, dy = m ? 32 : 36;
    const featureX = rowX + (m ? 67 : 83), timeX = featureX + 80, hotX = timeX + 64;
    const outX = rowX - 10;
    const toEncoder = 'M' + (ox+side/2+5) + ' ' + oy + ' H' + (ex-76);
    const toRows = m ? 'M239 97 V116 Q239 125 229 125 H23 Q12 125 12 136 V219'
      : 'M401 121 H448 Q457 121 457 131 V133 Q457 142 467 142 H489';
    s.packet(toEncoder, .04, .30, colors.violet);
    s.packet(toRows, .27, .58, colors.violet, 6);
    imageTile(g, ox-side/2, oy-side/2, side, row(20).frame);
    label(g, ox, oy-side/2-12, "Observation", "sv-label", "middle");
    label(g, ox, oy+side/2+20, "Decision 20", "sv-detail", "middle");
    const scan = box(s.moving, ox-side/2, oy-side/2, side, 2.5, "#e7bd7c", "none", 1);
    s.frame((t) => { const a=phase(t,.01,.29); scan.setAttribute("y",oy-side/2+a*(side-2));opacity(scan,Math.sin(a*Math.PI)); });
    nodeBlock(g, ex, ey, "DINOv3", true);
    if (!m) label(g, ex, ey+58, "384-D image embedding", "sv-detail", "middle");
    label(g, rowX, rowY-22, "Action", "sv-small");
    label(g, featureX+22, rowY-22, "Image", "sv-small", "middle");
    label(g, timeX+16, rowY-22, "Time left", "sv-small", "middle");
    label(g, hotX+27, rowY-22, "One-hot", "sv-small", "middle");
    moves.forEach((move, i) => {
      const y = rowY+i*dy;
      box(g, rowX-7, y-12, hotX-rowX+74, 25, colors.white, "#d2dcda", 4);
      label(g, rowX+2, y+4, move, "sv-detail");
      const cells=svg(g,"g");
      const embedding=svg(s.moving,"g");
      featureGlyph(embedding,0,-7,8);
      box(cells,timeX,y-8,33,16,"#e7eeea","none",2);
      label(cells,timeX+16.5,y+4,"0.62","sv-small","middle");
      for(let a=0;a<4;a++){
        box(cells,hotX+a*15,y-8,13,16,a===i ? "#c99f7b" : "#f1e6d7","none",2);
        label(cells,hotX+a*15+6.5,y+4,a===i ? "1":"0","sv-small","middle");
      }
      s.frame((t)=>{
        const p=phase(t,.32+i*.087,.62+i*.078);
        const sx=m?ex:ex+72, sy=m?ey+34:ey;
        place(embedding,mix(sx,featureX,p),mix(sy,y,p)-Math.sin(p*Math.PI)*(m?0:12));
        opacity(embedding,Math.min(1,p*7));
        opacity(cells,.12+.88*p);
        place(cells,-9*(1-p),0);
      });
    });
    if (m) label(g,175,304,"One query row per possible move","sv-label","middle");
    else label(g,(outX+hotX+67)/2,231,"Four candidate queries","sv-label","middle");
  }

  function score(s) {
    const m = s.compact, g = s.base;
    const inputX = m ? 20 : 45, topY = m ? 37 : 55, bottomY = m ? 118 : 166;
    const ex = m ? 250 : 376, ey = m ? 78 : 121;
    const rackWidth = m ? 109 : 156;
    const bx = m ? 84 : 590, bw = m ? 163 : 175, firstY=m ? 197 : 70, dy=m ? 30 : 37;
    function rack(y, title, isContext) {
      label(g,inputX,y-9,title,"sv-label");
      box(g,inputX,y,rackWidth,40,"#fffefa","#c2cfce");
      for(let i=0;i<3;i++) {
        for(let k=0;k<4;k++) box(g,inputX+8+k*10,y+5+i*10,8,7,colors.lilac,"none",1);
        box(g,inputX+50,y+5+i*10,rackWidth-60,7,isContext ? colors.mint : colors.peach,"none",1);
      }
      const sx=inputX+rackWidth+2, sy=y+19, dest=ex-75;
      const wire='M'+sx+' '+sy+' C'+(sx+25)+' '+sy+' '+(dest-26)+' '+ey+' '+dest+' '+ey;
      s.packet(wire,isContext ? .08:.02,isContext ? .44:.36,isContext ? colors.teal : colors.violet);
    }
    rack(topY,"Action queries",false); rack(bottomY,"Fixed context Cᵢ",true);
    nodeBlock(g,ex,ey,"TabPFN-3.5",false);
    const outputWire=m ? 'M250 110 V155 Q250 162 243 162 H187' : 'M451 121 H501 Q510 121 510 112 V95 H531';
    s.packet(outputWire,.39,.61,colors.sand);
    label(g,m ? 21:538,firstY-23,"Predicted return by action","sv-label");
    const decision=row(20);
    moves.forEach((move,i)=>{
      const y=firstY+i*dy, chosen=i===decision.action;
      label(g,bx-9,y+5,move,"sv-detail","end");
      box(g,bx,y-5,bw,10,"#e1e7e3","none",3);
      const bar=box(g,bx,y-5,1,10,chosen ? colors.teal : "#adbabd","none",3);
      const val=label(g,bx+bw+11,y+5,printed(decision.q[i]),"sv-mono");
      const mark=chosen ? dot(g,bx-58,y,3.5,colors.teal) : null;
      s.frame(t=>{const a=phase(t,.39+i*.048,.72+i*.048);bar.setAttribute("width",Math.max(.7,a*decision.q[i]*bw));opacity(val,.24+.76*a);if(mark)opacity(mark,phase(t,.77,.87));});
    });
    const chosen=label(g,m?175:671,m?316:231,"Execute Up · 0.817","sv-value","middle");
    s.frame(t=>opacity(chosen,phase(t,.76,.91)));
  }

  function labelReturns(s) {
    const m=s.compact, g=s.base, ids=[20,21,22,23];
    const backAt=[.76,.54,.32,.10];
    const centers=m ? [60,125,190,255] : [117,333,549,765];
    if(m){
      label(g,19,24,"Step","sv-small"); label(g,117,24,"Reward","sv-small"); label(g,198,24,"Stored Q̂","sv-small"); label(g,282,24,"Return G","sv-small");
    }
    ids.forEach((id,i)=>{
      const d=row(id), c=centers[i];
      let output;
      if(m){
        box(g,12,c-26,323,50,colors.white,"#bfcac8",5);
        label(g,23,c+5,String(id),"sv-mono"); imageTile(g,61,c-14,28,d.frame);
        label(g,137,c+5,id===23?"1":"0","sv-mono","middle");
        label(g,220,c+5,printed(d.recordedQ),"sv-mono","middle");
        output=label(g,299,c+5,printed(d.target),"sv-value","middle");
      }else{
        box(g,c-80,39,160,166,colors.white,"#bdcbc9",7);
        label(g,c,62,"Decision "+id,"sv-label","middle");
        imageTile(g,c-54,83,45,d.frame);
        label(g,c+2,100,"Reward","sv-small");
        label(g,c+2,121,id===23?"+1":"0","sv-value");
        label(g,c,151,"Stored Q̂  "+printed(d.recordedQ),"sv-mono","middle");
        box(g,c-69,166,138,28,"#e2ece5","none",3);
        output=label(g,c,186,"G  "+printed(d.target),"sv-value","middle");
      }
      s.frame(t=>{const u=phase(t,backAt[i],backAt[i]+.105);opacity(output,.05+.95*u);place(output,0,(1-u)*5);});
      if(i<3){
        const dpath=m ? 'M342 '+centers[i+1]+' V'+c : 'M'+(centers[i+1]-82)+' 180 H'+(c+82);
        s.packet(dpath,backAt[i+1]+.06,backAt[i]+.055,colors.teal,4);
      }
    });
    label(g,s.width/2,m?309:233,"Return labels propagate backward from the last reward","sv-detail","middle");
  }

  function retain(s){
    const m=s.compact, g=s.base;
    const x=m?38:94,y=m?66:87,cell=m?37:137,boxW=m?274:122,boxH=m?32:83;
    const windowW=m?boxW:cell*4+boxW,windowH=m?cell*4+boxH:boxH;
    label(g,s.width/2,m?34:49,"FIFO context · five visible slots","sv-head","middle");
    box(g,x-5,y-5,windowW+10,windowH+10,"#e8eeea","#aebfba",6);
    const defs=svg(g,"defs"),mask=svg(defs,"clipPath",{id:"fifo-window"});
    box(mask,x,y,windowW,windowH,"white","none",3);
    const strip=svg(g,"g",{"clip-path":"url(#fifo-window)"}),items=svg(strip,"g");
    for(let i=0;i<9;i++){
      const id=15+i,d=row(id),cx=m?x:x+i*cell,cy=m?y+i*cell:y;
      box(items,cx,cy,boxW,boxH,i<5?"#f7f8f4":"#dfebe4",i<5?"#c6d0ca":"#7b9d8f",4);
      if(m){
        label(items,cx+10,cy+21,"Step "+id,"sv-mono");
        featureGlyph(items,cx+94,cy+8,7);
        label(items,cx+boxW-10,cy+21,"G "+printed(d.target),"sv-mono","end");
      }else{
        label(items,cx+11,cy+21,"Step "+id,"sv-mono");
        featureGlyph(items,cx+11,cy+32,7);
        label(items,cx+11,cy+69,"G "+printed(d.target),"sv-value");
      }
    }
    const status=label(g,s.width/2,m?291:215,"","sv-label","middle");
    s.frame(t=>{
      let offset=0;
      for(let i=0;i<4;i++) offset+=phase(t,.12+i*.185,.26+i*.185);
      place(items,m?0:-offset*cell,m?-offset*cell:0);
      const n=Math.round(offset);
      status.textContent=n===0 ? "Oldest row first · newest row last" : "Append step "+(19+n)+" · release step "+(14+n);
    });
  }

  function groupRows(s){
    const m=s.compact, g=s.base;
    const bankX=m?12:32,bankY=m?20:55, bankW=m?326:275,bankH=m?62:131;
    const binX=m?12:410,binY=m?112:22,binW=m?326:436,binH=m?55:57,binGap=m?62:73;
    box(g,bankX,bankY,bankW,bankH,"#f4f3fa","#bab8d6",7);
    label(g,bankX+11,bankY+(m?16:22),"Experience store · 11 rows","sv-label");
    if(!m) label(g,bankX+11,bankY+bankH+24,"Rows carry their original decision IDs","sv-detail");
    const ids=groups.flatMap(group=>group.ids);
    const input=(i)=>m ? [bankX+18+i*29,bankY+41] : [bankX+26+(i%6)*43,bankY+56+Math.floor(i/6)*41];
    const target=(j,k)=>m ? [binX+178+k*30,binY+j*binGap+31] : [binX+215+k*45,binY+j*binGap+30];
    groups.forEach((group,j)=>{
      const y=binY+j*binGap;
      box(g,binX,y,binW,binH,colors.white,"#a29dcc",6);
      const size=m?25:31;
      imageTile(g,binX+11,y+(binH-size)/2,size,group.frame);
      label(g,binX+(m?48:59),y+23,group.name+" · "+group.action,"sv-label");
      label(g,binX+(m?48:59),y+42,"Time bin "+group.bin,"sv-small");
      group.ids.forEach((id,k)=>{
        const i=ids.indexOf(id),[sx,sy]=input(i),[tx,ty]=target(j,k);
        box(g,sx-(m?11:15),sy-11,m?22:30,22,"none","#d6d7df",3);
        box(g,tx-(m?11:15),ty-11,m?22:30,22,"#f4f3fa","none",3);
        const tile=token(s.moving,id,m?22:30,22);
        s.frame(t=>{
          const u=phase(t,.05+i*.069,.25+i*.069);
          const bend=Math.sin(Math.PI*u);
          place(tile,mix(sx,tx,u)+(m?-13:0)*bend,mix(sy,ty,u)+(m?0:-19)*bend);
        });
      });
    });
    label(g,s.width/2,m?314:240,"Match action, time bin and visual anchor","sv-detail","middle");
  }

  function allocate(s){
    const m=s.compact,g=s.base;
    const left=m?49:149,right=m?168:493,biasX=m?204:588,slotX=m?258:713;
    const start=m?91:80,dy=m?66:58;
    const yLegend=m?23:22, legendL=m?23:160,legendR=m?182:377;
    dot(g,legendL,yLegend-4,4.2,colors.sand);
    label(g,legendL+10,yLegend,"Mean prediction","sv-detail");
    dot(g,legendR,yLegend-4,4.2,colors.violet);
    label(g,legendR+10,yLegend,"Mean return","sv-detail");
    label(g,(left+right)/2,start-(m?33:28),"Value (0–1)","sv-small","middle");
    label(g,biasX,start-(m?33:28),"Bias |d|","sv-small","middle");
    label(g,slotX+(m?19:26),start-(m?33:28),"Slots","sv-small","middle");
    groups.forEach((group,i)=>{
      const y=start+i*dy;
      label(g,m?14:52,y+5,group.name,"sv-group-label");
      path(g,'M'+left+' '+y+' H'+right,"sv-wire");
      const u=left+group.meanQ*(right-left), v=left+group.mean*(right-left);
      const stem=svg(g,"line",{x1:u,x2:u,y1:y,y2:y,stroke:"#9ba1b7","stroke-width":2.5});
      dot(g,u,y,5,colors.sand,colors.white);
      const actual=dot(g,u,y,5,colors.violet,colors.white);
      const val=label(g,biasX,y+5,printed(group.bias),"sv-mono","middle");
      s.frame(t=>{const f=phase(t,.05+i*.055,.35+i*.055);const px=mix(u,v,f);actual.setAttribute("cx",px);stem.setAttribute("x2",px);opacity(val,.18+.82*f);});
      for(let k=0;k<group.picked.length;k++){
        const x=slotX+k*(m?25:33), size=m?18:22;
        box(g,x-size/2,y-size/2,size,size,"#f5f3f4","#c8c8cf",3);
        const slip=box(s.moving,-size/2,-size/2,size,size,k===0 ? colors.violet : colors.sand,colors.white,3);
        const a=k===0 ? .39+i*.047 : .65+i*.046;
        s.frame(t=>{const f=phase(t,a,a+.15);place(slip,x+(1-f)*(m?16:31),y-(1-f)*20);opacity(slip,f);});
      }
    });
    const y=m?277:226;
    box(g,m?37:250,y-9,10,10,colors.violet,"none",2);label(g,m?52:268,y,"Base coverage","sv-detail");
    box(g,m?186:455,y-9,10,10,colors.sand,"none",2);label(g,m?201:473,y,"Bias-weighted extra","sv-detail");
    if(m) label(g,175,310,"Three base slots + two extra slots","sv-small","middle");
  }

  function balance(s){
    const m=s.compact,g=s.base;
    const plotCenter=m?223:265,spread=m?82:126;
    const yy=m?55:70,dy=m?39:53;
    const tableX=m?18:535, tableY=m?165:25, tableW=m?314:283;
    const finalIds=groups.flatMap(group=>group.picked).sort((a,b)=>a-b);
    label(g,m?14:37,m?22:30,"Returns on either side of each group mean","sv-label");
    const tableBox = m ? 130 : 180;
    box(g,tableX,tableY,tableW,tableBox,"#edf2ed","#a4bbb1",7);
    label(g,tableX+13,tableY+21,"Next context Cᵢ₊₁","sv-label");
    label(g,tableX+tableW-10,tableY+21,"Original G","sv-small","end");
    const dest=(id)=>[tableX+(m?49:38),tableY+(m?37:45)+finalIds.indexOf(id)*(m?19:26)];
    for(const id of finalIds){
      const [x,y]=dest(id);
      box(g,tableX+7,y-(m?8:11),tableW-14,m?16:22,colors.white,"none",2);
      const features=svg(g,"g");
      featureGlyph(features,tableX+(m?109:86),y-7,m?5:7);
      const raw=label(features,tableX+tableW-13,y+4,printed(row(id).target),"sv-mono","end");
      raw.setAttribute("data-target-row",id);
      const n=finalIds.indexOf(id);
      s.frame(t=>opacity(features,.09+.91*phase(t,.24+n*.102,.42+n*.102)));
    }
    groups.forEach((group,j)=>{
      const y=yy+j*dy;
      label(g,m?14:38,y+5,group.name,"sv-group-label");
      const xLabel=m?39:70;
      label(g,xLabel,y+4,"μ "+printed(group.mean),"sv-small");
      path(g,'M'+(plotCenter-spread-5)+' '+y+' H'+(plotCenter+spread+5),"sv-wire");
      const meanTick=svg(g,"line",{x1:plotCenter,x2:plotCenter,y1:y-12,y2:y+12,stroke:"#7b8990","stroke-width":1.4});
      meanTick.setAttribute("stroke-dasharray","2 2");
      const maxDistance=Math.max(...group.ids.map(id=>Math.abs(row(id).target-group.mean)));
      group.ids.forEach(id=>{
        const diff=row(id).target-group.mean, px=plotCenter+spread*diff/maxDistance;
        const picked=group.picked.includes(id);
        const point=dot(g,px,y,m?4.8:5.8,diff>0?colors.teal:colors.berry,colors.white);
        if(!picked) {opacity(point,.34);return;}
        const n=finalIds.indexOf(id), [tx,ty]=dest(id);
        const halo=dot(g,px,y,m?7.8:9,"none",diff>0?colors.teal:colors.berry);
        const chip=token(s.moving,id,m?23:28,m?15:18);
        s.frame(t=>{
          const a=.14+n*.102;
          opacity(halo,phase(t,a-.07,a));
          const f=phase(t,a,a+.23);
          place(chip,mix(px,tx,f),mix(y,ty,f)-Math.sin(f*Math.PI)*(m?7:20));
          opacity(chip,Math.min(1,f*8));
        });
      });
    });
    const ready=svg(g,"g"), chipX=m?126:316, chipY=m?308:223;
    box(ready,chipX,chipY-11,m?88:122,22,colors.peach,"#b18a6b",4);
    label(ready,chipX+(m?44:61),chipY+4,"TabPFN-3.5","sv-small","middle");
    label(ready,m?227:305,chipY+4,"Next episode","sv-detail",m?"start":"end");
    s.packet(m?'M58 296 V308 H124':'M679 205 V223 H441',.73,.94,colors.teal,4);
    s.frame(t=>opacity(ready,.15+.85*phase(t,.71,.93)));
  }

  const stages = [
    {id:"encode", seconds:6.4, title:"One observation, four action queries",
      copy:"Frozen DINOv3 maps the Maze image to 384 features. Copy that embedding and the remaining horizon into four rows. Only the one-hot action field changes.",
      formula:"xₜ(a) = [φ(oₜ), 1 − t/H, one-hot(a)]", source:"Maze · episode 874 · decision 20",
      description:"A Maze observation passes through DINOv3. Four rows share an image embedding and a remaining-time fraction of 0.62. Each row encodes a different move.", render:encode},
    {id:"score", seconds:6.8, title:"Score each move against the current context",
      copy:"TabPFN-3.5 reads the action queries alongside labeled rows from earlier episodes. Up has the highest predicted return at this decision. VIMC executes it and retains its action-time prediction. The context stays fixed until the episode ends.",
      formula:"Q̂ₜ(a) = f(xₜ(a) | Cᵢ)", source:"Maze · episode 874 · decision 20",
      description:"Predicted returns are Up 0.817, Right 0.224, Down 0.307 and Left 0.682. Up is executed. The context and model weights are fixed within this episode.", render:score},
    {id:"label", seconds:7.1, title:"Carry the final reward back through the episode",
      copy:"Maze gives a reward of 1 at the goal. Working backward from decision 23 labels each executed action with its discounted return. The prediction recorded before acting stays alongside the row for later comparison.",
      formula:"Gₜ = rₜ + γ Gₜ₊₁,   γ = 0.99", source:"Maze · episode 874 · decisions 20–23",
      description:"The last four immediate rewards are zero, zero, zero and one. In reverse order, the return labels become 1, 0.990, 0.980 and 0.970. Computing them takes no extra model queries.", render:labelReturns},
    {id:"retain", seconds:6.6, title:"VIMC keeps the newest labeled rows",
      copy:"At the episode boundary, append each pair of action features and observed return to a bounded FIFO buffer. When all slots are occupied, the oldest row leaves. The buffer becomes the context for the next episode.",
      formula:"Cᵢ₊₁ = newest K labeled rows", source:"VIMC · five-slot FIFO example",
      description:"Five context slots initially display decisions 15 to 19. Each new row displaces the oldest. The final five rows are decisions 19 to 23.", render:retain},
    {id:"group", seconds:7.4, title:"VIMC-Pro groups repeat visits before choosing rows",
      copy:"VIMC-Pro keeps a larger store. A row can join a group with the same action and time bin when its embedding matches the group’s fixed visual anchor. Otherwise it starts a new group. Here, eleven rows fall into three groups.",
      formula:"Same action and time bin · cosine ≥ 0.995", source:"VIMC-Pro · 11 recorded rows · 3 groups",
      description:"Decisions 1 and 3 share the same image, left action and time bin 9. Decisions 6 through 10 share the down action and bin 8. Decisions 11 through 14 share the down action and bin 7.", render:groupRows},
    {id:"allocate", seconds:7.5, title:"Reserve coverage, then allocate by prediction bias",
      copy:"Base slots rotate among the least recently covered groups. Extra slots favor a persistent gap between observed returns and recorded predictions, weighted toward recent episodes. In this five-slot draw, the first and third groups each receive an extra slot.",
      formula:"d = |weighted mean(G − Q̂)|\nExtra-slot weight ∝ d / (d + d̄)\nd̄ = mean group bias", source:"VIMC-Pro · 3 base slots + 2 extra slots",
      description:"Absolute group biases are 0.707, 0.080 and 0.188. The example gives each group one base slot, then two bias-weighted extras, producing quotas of two, one and two.", render:allocate},
    {id:"balance", seconds:8.1, title:"Select from both sides and reuse the observed returns",
      copy:"Within each group, alternate between returns above and below its mean when both sides and enough slots are available. Each selected row carries its original return into the next context. The same frozen regressor reads this new table on the next episode.",
      formula:"Selected (xₜ, Gₜ) pairs form Cᵢ₊₁", source:"VIMC-Pro · 5 selected rows",
      description:"Rows 1, 3, 8, 12 and 13 move into the next context. Their original Monte Carlo returns are 0.802, 0.818, 0.860, 0.895 and 0.904. The next episode uses the same frozen models.", render:balance}
  ];

  const starts=[];
  let duration=0;
  for(const stage of stages){ starts.push(duration); duration+=stage.seconds; }
  const byId=(id)=>document.getElementById(id);
  const tabs=Array.from(film.querySelectorAll('[role="tab"]'));
  const play=byId("film-play"),seek=byId("film-seek"),panel=byId("film-panel");
  const motion=matchMedia("(prefers-reduced-motion: reduce)");
  const prefs={compact:false, visible:false, wantsPlay:!motion.matches};
  let time=motion.matches ? stages[0].seconds*.94 : 0;
  let index=-1,scene=null,raf=0,previousTime=null;
  let focusedStage=null;
  let stillPreview=motion.matches;
  seek.max=Math.round(duration*100);
  const clock=(sec)=>Math.floor(sec/60)+":"+String(Math.floor(sec%60)).padStart(2,"0");

  function build(which){
    index=which;
    const stage=stages[index];
    canvas.replaceChildren();
    canvas.toggleAttribute("data-compact",prefs.compact);
    canvas.setAttribute("viewBox",prefs.compact?"0 0 350 324":"0 0 880 245");
    canvas.dataset.scene=stage.id;
    svg(canvas,"title",{id:"scene-title"},stage.title);
    svg(canvas,"desc",{id:"scene-description"},stage.description);
    scene=new Scene(prefs.compact);
    stage.render(scene);
    byId("film-heading").textContent=stage.title;
    byId("film-copy").textContent=stage.copy;
    byId("film-formula").textContent=stage.formula;
    byId("film-source").textContent=stage.source;
    panel.setAttribute("aria-labelledby",tabs[index].id);
    tabs.forEach((tab,i)=>{
      tab.setAttribute("aria-selected",String(i===index));
      tab.tabIndex=i===(focusedStage ?? index)?0:-1;
    });
    byId("film-back").disabled=index===0;
    byId("film-next").disabled=index===stages.length-1;
  }

  function paint(force=false){
    let which=0;
    while(which+1<stages.length && time>=starts[which+1]) which++;
    const stageChanged=force||index!==which;
    if(stageChanged) build(which);
    const local=clip((time-starts[index])/stages[index].seconds);
    scene.draw(local);
    const sliderValue=Math.round(time*100);
    if(Number(seek.value)!==sliderValue) seek.value=sliderValue;
    seek.style.setProperty("--progress",(100*time/duration).toFixed(2)+"%");
    tabs[index].style.setProperty("--stage-progress",(local*100).toFixed(1)+"%");
    const seconds=Math.floor(time);
    if(paint.seconds!==seconds || stageChanged){
      byId("film-time").textContent=clock(time)+" / "+clock(duration);
      seek.setAttribute("aria-valuetext",stages[index].id+" · "+clock(time)+" of "+clock(duration));
      paint.seconds=seconds;
    }
  }

  function controls(){
    const active=prefs.wantsPlay && time<duration;
    play.toggleAttribute("data-playing",active);
    const word=time>=duration?"Replay":active?"Pause":"Play";
    const text=byId("film-play-label");
    if(text.textContent!==word) text.textContent=word;
    play.setAttribute("aria-label",word+" method animation");
  }

  function tick(now){
    if(previousTime!==null) time=Math.min(duration,time+Math.max(0,now-previousTime)/1000);
    previousTime=now;
    paint();
    if(time>=duration){
      prefs.wantsPlay=false; raf=0; previousTime=null;controls();
    }else{
      raf=requestAnimationFrame(tick);
    }
  }

  function sync(){
    const run=prefs.wantsPlay && prefs.visible && !document.hidden && time<duration;
    if(run && !raf){ previousTime=null; raf=requestAnimationFrame(tick); }
    if(!run && raf){ cancelAnimationFrame(raf); raf=0; previousTime=null; }
    controls();
  }
  function jump(i){
    const n=clip(i,0,stages.length-1);
    stillPreview=!prefs.wantsPlay;
    time=starts[n]+(prefs.wantsPlay?0:stages[n].seconds*.96);
    previousTime=null;
    paint();sync();
    byId("film-status").textContent=stages[n].title;
  }

  tabs.forEach((tab,i)=>{
    tab.addEventListener("click",()=>{focusedStage=i;jump(i);});
    tab.addEventListener("keydown",(e)=>{
      const targets={ArrowLeft:(i+stages.length-1)%stages.length,ArrowRight:(i+1)%stages.length,Home:0,End:stages.length-1};
      if(!(e.key in targets))return;
      e.preventDefault();const dest=targets[e.key];tabs[dest].focus();focusedStage=dest;jump(dest);
    });
  });
  film.querySelector('[role="tablist"]').addEventListener("focusout",(event)=>{
    if(tabs.includes(event.relatedTarget)) return;
    focusedStage=null;
    tabs.forEach((tab,i)=>{tab.tabIndex=i===index?0:-1;});
  });
  byId("film-back").addEventListener("click",()=>jump(index-1));
  byId("film-next").addEventListener("click",()=>jump(index+1));
  play.addEventListener("click",()=>{
    if(time>=duration) time=0;
    else if(stillPreview) time=starts[index];
    stillPreview=false;
    paint();
    prefs.wantsPlay=!prefs.wantsPlay;
    sync();
  });
  seek.addEventListener("input",()=>{
    prefs.wantsPlay=false;stillPreview=false;
    time=Math.min(duration,Number(seek.value)/100);
    paint();sync();
  });
  byId("watch-method").addEventListener("click",()=>{
    time=0;prefs.wantsPlay=true;stillPreview=false;previousTime=null;paint();sync();
  });
  motion.addEventListener("change",()=>{
    if(motion.matches){prefs.wantsPlay=false;stillPreview=true;time=starts[index]+stages[index].seconds*.96;paint();sync();}
  });
  document.addEventListener("visibilitychange",sync);
  film.dataset.ready="";
  prefs.compact=canvas.parentElement.clientWidth<650;
  paint(true);controls();
  new ResizeObserver(([entry])=>{
    const compact=entry.contentRect.width<650;
    if(compact!==prefs.compact){prefs.compact=compact;paint(true);}
  }).observe(canvas.parentElement);
  new IntersectionObserver(([entry])=>{prefs.visible=entry.isIntersecting;sync();},
    {threshold:[0,.13]}).observe(canvas);
})();
