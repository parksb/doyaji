from __future__ import annotations

import datetime
import html
import sys
from bisect import bisect_left
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import msgspec
import numpy as np

from doyaji.models import Comparison, Result, Trade
from doyaji_cli.render import fmt_num, fmt_pct, import_chart_dep, rolling_rows

_PALETTE = (
    "#2b6cb0",
    "#e0a100",
    "#0d9488",
    "#dc2626",
    "#7c3aed",
    "#ea580c",
    "#475569",
    "#0891b2",
)

_MONTH_LABELS = (
    "Jan",
    "Feb",
    "Mar",
    "Apr",
    "May",
    "Jun",
    "Jul",
    "Aug",
    "Sep",
    "Oct",
    "Nov",
    "Dec",
)

_KIND_TO_ID = {"buy": 0, "sell": 1, "rebalance": 2}

_REPORT_CSS = """
*{box-sizing:border-box;}
body{font-family:system-ui,-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;
  max-width:1520px;margin:24px auto;padding:0 24px 48px;color:#111827;background:#fff;
  -webkit-font-smoothing:antialiased;}
header.top{padding-bottom:14px;border-bottom:1px solid #e5e7eb;margin-bottom:22px;}
.title-row{display:flex;flex-wrap:wrap;align-items:baseline;justify-content:space-between;gap:10px;}
h1{font-size:1.38rem;font-weight:700;margin:0;letter-spacing:-0.01em;}
p.meta{color:#6b7280;margin:4px 0 0;font-size:.86rem;}
.badges{display:flex;flex-wrap:wrap;gap:14px;margin-top:10px;font-size:.82rem;color:#374151;}
.badge{display:inline-flex;align-items:center;gap:6px;font-weight:600;}
.swatch{display:inline-block;width:9px;height:9px;border-radius:50%;flex:none;}
.layout-split{display:grid;grid-template-columns:minmax(0,1fr) var(--side-w,360px);
  gap:24px;align-items:start;}
.main-col{min-width:0;display:flex;flex-direction:column;gap:18px;}
.side-col{min-width:0;display:flex;flex-direction:column;gap:20px;}
.side-col>*{min-width:0;}
.side-primary{min-width:0;display:flex;flex-direction:column;gap:20px;}
.chart-card{border:1px solid #edf0f4;border-radius:8px;padding:10px 10px 6px;background:#fff;}
.chart-summary{margin-top:6px;padding:8px 6px 2px;border-top:1px solid #f1f5f9;}
.chart-summary table{font-size:.73rem;}
.chart-summary th{background:#fafbfc;color:#64748b;padding:4px 6px;font-weight:600;}
.chart-summary td{padding:3.5px 6px;}
.chart-summary tr.strat-row{cursor:pointer;user-select:none;transition:opacity .12s ease;}
.chart-summary tr.strat-row:hover td{background:#f1f5f9;}
.chart-summary tr.strat-row.off{opacity:.38;}
.chart-summary tr.strat-row.off .kv-name{text-decoration:line-through;color:#6b7280;}
.chart-toolbar{display:flex;flex-wrap:wrap;gap:12px;align-items:center;
  justify-content:flex-start;padding:0 2px;}
.ctrl-group{display:inline-flex;align-items:center;gap:6px;font-size:11px;color:#6b7280;}
.seg{display:inline-flex;border:1px solid #d1d5db;border-radius:5px;
  overflow:hidden;background:#fff;}
.seg button{appearance:none;border:0;border-right:1px solid #d1d5db;background:#fff;color:#4b5563;
  font:500 11px/1 system-ui,-apple-system,sans-serif;padding:4px 9px;cursor:pointer;}
.seg button:last-child{border-right:0;}
.seg button:hover{background:#f3f4f6;color:#111827;}
.seg button.active{background:#f1f5f9;color:#111827;font-weight:600;}
h2{font-size:.94rem;font-weight:700;margin:0 0 8px;color:#111827;
  border-bottom:1px solid #e5e7eb;padding-bottom:5px;}
.wide-block{margin-bottom:20px;}
.tbl-wrap{overflow-x:auto;}
table{width:100%;border-collapse:collapse;font-size:.78rem;font-variant-numeric:tabular-nums;}
th,td{padding:3.5px 6px;border-bottom:1px solid #f1f5f9;text-align:right;white-space:nowrap;}
th:first-child,td:first-child{text-align:left;}
td:first-child{color:#374151;}
th{background:#f8fafc;color:#374151;font-weight:600;border-bottom:1px solid #e2e8f0;padding:6px;}
tr:hover td{background:#f8fafc;}
tr.sep td{padding:0;height:1px;background:#e2e8f0;border-bottom:none;}
tr.sep:hover td{background:#e2e8f0;}
.kv-name{display:inline-flex;align-items:center;gap:6px;font-weight:600;color:#111827;}
.weights-list{margin:0;padding:0;list-style:none;font-size:.78rem;color:#374151;}
.weights-list li{padding:5px 0;border-bottom:1px solid #f1f5f9;line-height:1.45;}
.warn{background:#fef3c7;color:#92400e;padding:10px 14px;
  border-radius:6px;font-size:.84rem;margin:0 0 18px;}
footer{margin-top:28px;padding-top:14px;border-top:1px solid #e5e7eb;
  font-size:.78rem;color:#6b7280;line-height:1.55;}
@media(max-width:1120px){.layout-split{grid-template-columns:1fr;}
  .side-col{display:contents;}.side-primary{order:-1;}.main-col{order:0;}
  .side-col>:not(.side-primary){order:1;}}
@media print{body{margin:0;padding:12px;}.chart-card{break-inside:avoid;}}
"""

_REPORT_JS = """
(function(){
var D=window._DOYAJI;if(!D)return;
var CFG={
  responsive:true,displaylogo:false,
  modeBarButtonsToRemove:['lasso2d','select2d','autoScale2d']
};
var TS=[
  ['Buy','triangle-up','#16a34a',7],
  ['Sell','triangle-down','#dc2626',7],
  ['Rebalance','diamond','#475569',6]
];
var ML=['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec'];
var _scale='linear',_trades=false,_hidden={};
var _charts=[],_sync=[],_scaleTargets=[];
function esc(s){
  return String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
}
function rgba(hex,a){
  var h=hex.replace('#','');
  var r=parseInt(h.slice(0,2),16),g=parseInt(h.slice(2,4),16),b=parseInt(h.slice(4,6),16);
  return 'rgba('+r+','+g+','+b+','+a+')';
}
function isoDates(d0,dt){
  var p=d0.split('-'),base=Date.UTC(+p[0],+p[1]-1,+p[2]);
  return dt.map(function(off){return new Date(base+off*86400000).toISOString().slice(0,10);});
}
var X=D.d0&&D.dt?isoDates(D.d0,D.dt):[];
function baseLayout(title,h,b){
  return {
    title:{text:'<b>'+title+'</b>',x:0,xanchor:'left',font:{size:13,color:'#111827'}},
    height:h,paper_bgcolor:'#fff',plot_bgcolor:'#fff',hovermode:'x unified',
    hoverlabel:{bgcolor:'#fff',bordercolor:'#d1d5db',font:{size:11,color:'#111827'}},
    font:{
      family:"system-ui,-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif",
      size:11,color:'#4b5563'
    },
    margin:{l:52,r:16,t:36,b:b||38},
    legend:{
      orientation:'h',yanchor:'bottom',y:1.02,xanchor:'right',x:1,
      bgcolor:'rgba(255,255,255,0.85)',font:{size:11,color:'#374151'}
    },
    xaxis:{
      showgrid:true,gridcolor:'#eef1f5',gridwidth:1,
      showline:false,zeroline:false,tickfont:{size:10.5,color:'#6b7280'}
    },
    yaxis:{
      showgrid:true,gridcolor:'#eef1f5',gridwidth:1,showline:false,
      zeroline:true,zerolinecolor:'#cbd5e1',zerolinewidth:1,
      tickfont:{size:10.5,color:'#6b7280'}
    }
  };
}
function hline(y,dash,color,w){
  return {
    type:'line',xref:'paper',x0:0,x1:1,yref:'y',y0:y,y1:y,
    line:{width:w||1,dash:dash||'dot',color:color||'#94a3b8'}
  };
}
function vline(x,dash,color){
  return {
    type:'line',xref:'x',x0:x,x1:x,yref:'paper',y0:0,y1:1,
    line:{width:1,dash:dash||'dot',color:color||'#94a3b8'}
  };
}
function fmtNum(v){
  return Number(v).toLocaleString('en-US',{minimumFractionDigits:2,maximumFractionDigits:2});
}
function fmtTrade(name,day,kind,legs,more){
  var hdr='<b>'+esc(name)+' - '+TS[kind][0]+' ('+day+')</b>';
  var lines=legs.map(function(g){
    var sym=D.tk?D.tk[g[0]]:g[0];
    return (g[3]?'SELL':'BUY')+' '+fmtNum(g[1])+' '+esc(sym)+' @ '+fmtNum(g[2]);
  });
  if(more>0)lines.push('... (+'+more+' more)');
  return hdr+'<br>'+lines.join('<br>');
}
var tradeCache=D.s.map(function(st){
  var b=[[[],[],[]],[[],[],[]],[[],[],[]]];
  (st.tr||[]).forEach(function(ev){
    var idx=ev[0],k=ev[1],day=X[idx];
    if(day===undefined)return;
    b[k][0].push(idx);b[k][1].push(day);b[k][2].push(fmtTrade(st.n,day,k,ev[2],ev[3]||0));
  });
  return b;
});
function addTradeTraces(traces,yKey){
  var multi=D.s.length>1;
  D.s.forEach(function(st,si){
    var ys=st[yKey];if(!ys)return;
    for(var k=0;k<3;k++){
      var bk=tradeCache[si][k];if(!bk[0].length)continue;
      var style=TS[k];
      traces.push({
        type:'scatter',mode:'markers',x:bk[1],
        y:bk[0].map(function(di){return ys[di];}),
        name:multi?(style[0]+' ('+st.n+')'):style[0],
        meta:{s:si,t:1,ti:bk[0],yk:yKey},
        legendgroup:'trades-'+k,showlegend:false,visible:false,
        text:bk[2],hovertemplate:'%{text}<extra></extra>',
        marker:{symbol:style[1],size:style[3],color:style[2],line:{color:'#fff',width:0.7}}
      });
    }
  });
}
function renderAll(){
  var retT=D.s.map(function(st,si){
    return {
      type:'scatter',mode:'lines',x:X,y:st.r,name:st.n,meta:{s:si,t:0,yk:'r'},
      showlegend:false,line:{color:st.c,width:1.8},
      hovertemplate:'%{y:+.2f}%<extra>'+esc(st.n)+'</extra>'
    };
  });
  addTradeTraces(retT,'r');
  var retL=baseLayout('Cumulative Returns (%)',330,30);
  retL.yaxis.ticksuffix='%';retL.shapes=[hline(0)];
  Plotly.newPlot('doyaji-returns-chart',retT,retL,CFG);
  _charts.push('doyaji-returns-chart');_sync.push('doyaji-returns-chart');
  _scaleTargets.push({
    id:'doyaji-returns-chart',
    lin:'<b>Cumulative Returns (%)</b>',
    log:'<b>Cumulative Returns (Log, 1x Base)</b>'
  });

  if(D.vm&&document.getElementById('doyaji-vol-matched-chart')){
    var vmT=D.s.map(function(st,si){
      return {
        type:'scatter',mode:'lines',x:X,y:st.vm,name:st.n,meta:{s:si,t:0,yk:'vm'},
        showlegend:false,line:{color:st.c,width:1.8},
        hovertemplate:'%{y:+.2f}%<extra>'+esc(st.n)+'</extra>'
      };
    });
    addTradeTraces(vmT,'vm');
    var vmL=baseLayout('Cumulative Returns (Volatility Matched)',280,30);
    vmL.yaxis.ticksuffix='%';vmL.shapes=[hline(0)];
    Plotly.newPlot('doyaji-vol-matched-chart',vmT,vmL,CFG);
    _charts.push('doyaji-vol-matched-chart');_sync.push('doyaji-vol-matched-chart');
    _scaleTargets.push({
      id:'doyaji-vol-matched-chart',
      lin:'<b>Cumulative Returns (Volatility Matched)</b>',
      log:'<b>Cumulative Returns (Volatility Matched, Log)</b>'
    });
  }

  var ddT=D.s.map(function(st,si){
    return {
      type:'scatter',mode:'lines',x:X,y:st.dd,name:st.n,meta:{s:si,t:0},
      fill:'tozeroy',fillcolor:rgba(st.c,0.14),line:{color:st.c,width:1.4},
      showlegend:false,hovertemplate:'%{y:.2f}%<extra>'+esc(st.n)+'</extra>'
    };
  });
  addTradeTraces(ddT,'dd');
  var ddL=baseLayout('Underwater Drawdown (%)',235,38);
  ddL.yaxis.ticksuffix='%';ddL.yaxis.zerolinecolor='#94a3b8';
  Plotly.newPlot('doyaji-drawdown-chart',ddT,ddL,CFG);
  _charts.push('doyaji-drawdown-chart');_sync.push('doyaji-drawdown-chart');

  if(D.yrs&&D.yrs.length&&document.getElementById('doyaji-yearly-chart')){
    var yrT=D.s.map(function(st,si){
      return {
        type:'bar',x:D.yrs,y:st.yr,name:st.n,meta:{s:si,t:0},
        showlegend:false,marker:{color:st.c},
        hovertemplate:'%{y:+.2f}%<extra>'+esc(st.n)+'</extra>'
      };
    });
    var yrL=baseLayout('Calendar-Year TWRR (%)',260,38);
    yrL.barmode='group';yrL.yaxis.ticksuffix='%';yrL.yaxis.zerolinecolor='#94a3b8';
    if(D.ym!==null&&D.ym!==undefined){
      yrL.shapes=[hline(D.ym,'dash','#dc2626',1.2)];
      yrL.annotations=[{
        xref:'paper',x:1,yref:'y',y:D.ym,
        text:'Mean '+(D.ym>=0?'+':'')+D.ym.toFixed(1)+'%',
        showarrow:false,xanchor:'right',yanchor:'bottom',font:{size:10,color:'#dc2626'}
      }];
    }
    Plotly.newPlot('doyaji-yearly-chart',yrT,yrL,CFG);
    _charts.push('doyaji-yearly-chart');
  }

  if(D.rt&&document.getElementById('doyaji-rolling-chart')){
    var rx=(D.rx||[]).map(function(i){return X[i];});
    var rT=[];
    D.s.forEach(function(st,si){
      if(!st.rc||!st.rc.length)return;
      var sx=st.rx?st.rx.map(function(i){return X[i];}):rx;
      rT.push({
        type:'scatter',mode:'lines',x:sx,y:st.rc,name:st.n,meta:{s:si,t:0},
        showlegend:false,line:{color:st.c,width:1.7},
        hovertemplate:'%{y:+.2f}%<extra>'+esc(st.n)+'</extra>'
      });
    });
    var rL=baseLayout(D.rt,250,38);
    rL.yaxis.ticksuffix='%';rL.yaxis.zerolinecolor='#94a3b8';rL.shapes=[hline(0)];
    Plotly.newPlot('doyaji-rolling-chart',rT,rL,CFG);
    _charts.push('doyaji-rolling-chart');_sync.push('doyaji-rolling-chart');
  }

  if(D.rr&&document.getElementById('doyaji-risk-return-chart')){
    var maxV=D.rr[0],minC=D.rr[1],maxC=D.rr[2],rrT=[],ann=[];
    [0.5,1.0,1.5].forEach(function(sh){
      var ex=Math.min(maxV,maxC/sh),ey=ex*sh;
      if(ex<=0.5)return;
      rrT.push({
        type:'scatter',mode:'lines',x:[0,ex],y:[0,ey],showlegend:false,
        hoverinfo:'skip',line:{color:'#e2e8f0',width:1,dash:'dot'}
      });
      ann.push({
        x:ex,y:ey,text:'Sharpe '+sh.toFixed(1),showarrow:false,
        xanchor:'right',yanchor:'bottom',font:{size:9.5,color:'#94a3b8'}
      });
    });
    D.s.forEach(function(st,si){
      if(!st.rk)return;
      rrT.push({
        type:'scatter',mode:'markers+text',x:[st.rk[0]],y:[st.rk[1]],
        name:st.n,meta:{s:si,t:0},showlegend:false,text:[st.n],
        textposition:'top center',textfont:{size:10.5,color:'#1f2937'},
        marker:{size:11,color:st.c,line:{color:'#fff',width:1.5}},
        hovertemplate:st.rk[2]+'<extra></extra>'
      });
    });
    var rrL=baseLayout('Risk vs. Return (Volatility vs. CAGR)',270,44);
    rrL.hovermode='closest';rrL.annotations=ann;
    rrL.xaxis.title={text:'Annualized Volatility (%)',font:{size:10.5,color:'#6b7280'}};
    rrL.xaxis.ticksuffix='%';rrL.xaxis.range=[0,maxV];
    rrL.yaxis.title={text:'CAGR (%)',font:{size:10.5,color:'#6b7280'}};
    rrL.yaxis.ticksuffix='%';rrL.yaxis.range=[minC,maxC];
    Plotly.newPlot('doyaji-risk-return-chart',rrT,rrL,CFG);
    _charts.push('doyaji-risk-return-chart');
  }

  if(document.getElementById('doyaji-monthly-dist-chart')){
    var op=D.s.length>1?0.65:0.85,mdT=[];
    D.s.forEach(function(st,si){
      if(!st.hm||!st.hm.z)return;
      var mo=[];
      st.hm.z.forEach(function(row){
        row.forEach(function(v){if(v!==null)mo.push(v);});
      });
      if(!mo.length)return;
      mdT.push({
        type:'histogram',x:mo,name:st.n,meta:{s:si,t:0},
        showlegend:false,nbinsx:24,opacity:op,
        marker:{color:st.c,line:{color:'#fff',width:0.6}},
        hovertemplate:'%{x:+.1f}%: %{y} mo<extra>'+esc(st.n)+'</extra>'
      });
    });
    var mdL=baseLayout('Distribution of Monthly Returns (%)',230,38);
    mdL.barmode='overlay';mdL.xaxis.ticksuffix='%';
    mdL.yaxis.title={text:'Months',font:{size:10.5,color:'#6b7280'}};mdL.shapes=[vline(0)];
    Plotly.newPlot('doyaji-monthly-dist-chart',mdT,mdL,CFG);
    _charts.push('doyaji-monthly-dist-chart');
  }

  D.s.forEach(function(st,si){
    if(!st.hm)return;
    var cid='doyaji-hm-'+si;if(!document.getElementById(cid))return;
    var z=st.hm.z;
    var txt=z.map(function(row){
      return row.map(function(v){return v===null?'':(v>=0?'+':'')+v.toFixed(1)+'%';});
    });
    var hmL=baseLayout('Monthly Returns (%) - '+st.n,Math.max(230,24*st.hm.y.length+96),28);
    hmL.yaxis.autorange='reversed';hmL.yaxis.type='category';
    hmL.yaxis.showgrid=false;hmL.xaxis.showgrid=false;
    Plotly.newPlot(cid,[{
      type:'heatmap',z:z,x:ML,y:st.hm.y,text:txt,texttemplate:'%{text}',textfont:{size:9.5},
      zmid:0,xgap:1,ygap:1,colorscale:[[0,'#dc2626'],[0.5,'#f8fafc'],[1,'#16a34a']],
      colorbar:{title:'%',len:0.82,thickness:12},
      hovertemplate:'%{y}-%{x}: %{z:+.2f}%<extra></extra>'
    }],hmL,CFG);
  });

  if(D.cr&&document.getElementById('doyaji-corr-chart')){
    var ct=D.cr.t,cz=D.cr.z;
    var ctxt=cz.map(function(row){return row.map(function(v){return v.toFixed(2);});});
    var cL=baseLayout(D.cr.title,Math.max(290,38*ct.length+100),40);
    cL.margin.l=64;cL.yaxis.autorange='reversed';
    cL.yaxis.showgrid=false;cL.xaxis.showgrid=false;
    Plotly.newPlot('doyaji-corr-chart',[{
      type:'heatmap',z:cz,x:ct,y:ct,text:ctxt,texttemplate:'%{text}',textfont:{size:10},
      zmin:-1,zmax:1,zmid:0,xgap:1,ygap:1,
      colorscale:[[0,'#2b6cb0'],[0.5,'#f8fafc'],[1,'#dc2626']],
      colorbar:{title:'r',thickness:12},
      hovertemplate:'%{y} vs %{x}: %{z:.3f}<extra></extra>'
    }],cL,CFG);
  }
  bindSync();
}
function setActive(btn){
  btn.parentElement.querySelectorAll('button').forEach(function(b){b.classList.remove('active');});
  btn.classList.add('active');
}
function applyVis(gd){
  if(!gd||!gd.data)return;
  var idxs=[],vis=[],leg=[];
  gd.data.forEach(function(tr,i){
    if(!tr.meta||tr.meta.s===undefined)return;
    var on=!_hidden[tr.meta.s],show=tr.meta.t?(on&&_trades):on;
    idxs.push(i);vis.push(show?true:false);leg.push(tr.meta.t?show:false);
  });
  if(idxs.length)Plotly.restyle(gd,{visible:vis,showlegend:leg},idxs);
}
window.doyajiScale=function(btn,mode){
  setActive(btn);if(mode===_scale)return;
  var isLog=mode==='log';
  _scaleTargets.forEach(function(cfg){
    var gd=document.getElementById(cfg.id);if(!gd||!gd.data)return;
    var nextY=[],hover=[],idxs=[];
    gd.data.forEach(function(tr,i){
      idxs.push(i);
      var m=tr.meta||{},st=D.s[m.s],raw=st&&m.yk?st[m.yk]:null;
      var base=raw?(m.t?m.ti.map(function(di){return raw[di];}):raw):tr.y;
      nextY.push(isLog?base.map(function(v){return Math.max(1e-6,1+v/100);}):base);
      hover.push(
        m.t?'%{text}<extra></extra>'
        :(isLog?'%{y:.2f}x<extra>'+esc(tr.name)+'</extra>'
          :'%{y:+.2f}%<extra>'+esc(tr.name)+'</extra>')
      );
    });
    Plotly.restyle(gd,{y:nextY,hovertemplate:hover},idxs);
    Plotly.relayout(gd,{
      'yaxis.type':mode,'yaxis.ticksuffix':isLog?'x':'%',
      'title.text':isLog?cfg.log:cfg.lin,'shapes[0].y0':isLog?1:0,'shapes[0].y1':isLog?1:0
    });
  });
  _scale=mode;
};
window.doyajiTrades=function(btn,show){
  setActive(btn);_trades=show;
  _charts.forEach(function(id){applyVis(document.getElementById(id));});
};
window.doyajiToggleStrategy=function(idx){
  var next=!_hidden[idx];_hidden[idx]=next;
  document.querySelectorAll('[data-strategy-row="'+idx+'"]').forEach(function(row){
    row.classList.toggle('off',next);row.setAttribute('aria-pressed',next?'false':'true');
  });
  _charts.forEach(function(id){applyVis(document.getElementById(id));});
  document.querySelectorAll('[data-strategy-idx="'+idx+'"]').forEach(function(el){
    el.style.display=next?'none':'';
  });
};
function ensureLine(gd){
  var svgs=gd.querySelectorAll('svg.main-svg');if(!svgs.length)return null;
  var svg=svgs[svgs.length-1],line=svg.querySelector('line.doyaji-sync-line');
  if(!line){
    line=document.createElementNS('http://www.w3.org/2000/svg','line');
    line.setAttribute('class','doyaji-sync-line');line.setAttribute('stroke','#64748b');
    line.setAttribute('stroke-width','1');line.setAttribute('stroke-dasharray','4,3');
    line.setAttribute('pointer-events','none');line.style.display='none';
    svg.appendChild(line);
  }
  return line;
}
function hideSync(){
  _sync.forEach(function(id){
    var gd=document.getElementById(id);if(!gd)return;
    gd.querySelectorAll('line.doyaji-sync-line').forEach(function(l){l.style.display='none';});
  });
}
function showSync(srcId,xVal){
  _sync.forEach(function(id){
    var gd=document.getElementById(id);if(!gd||!gd._fullLayout)return;
    var line=ensureLine(gd);if(!line)return;
    if(id===srcId){line.style.display='none';return;}
    var xa=gd._fullLayout.xaxis,ya=gd._fullLayout.yaxis;
    if(!xa||!ya||typeof xa.d2p!=='function'){line.style.display='none';return;}
    var px=xa.d2p(xVal);
    if(!isFinite(px)||px<0||px>xa._length){line.style.display='none';return;}
    var xPos=xa._offset+px;
    line.setAttribute('x1',xPos);line.setAttribute('x2',xPos);
    line.setAttribute('y1',ya._offset);line.setAttribute('y2',ya._offset+ya._length);
    line.style.display='';
  });
}
function bindSync(){
  _sync.forEach(function(id){
    var gd=document.getElementById(id);
    if(!gd||typeof gd.on!=='function'||gd._doyajiSyncBound)return;
    gd._doyajiSyncBound=true;
    gd.on('plotly_hover',function(ev){
      if(ev&&ev.points&&ev.points.length)showSync(id,ev.points[0].x);
    });
    gd.on('plotly_unhover',hideSync);
    gd.on('plotly_relayout',hideSync);
    gd.addEventListener('mouseleave',hideSync);
  });
}
if(typeof Plotly!=='undefined'){renderAll();}
else{window.addEventListener('load',function(){if(typeof Plotly!=='undefined')renderAll();});}
})();
"""


def write_html_report(comparison: Comparison, output_path: Path) -> Path:
    """Write a standalone interactive Plotly HTML tear-sheet matching JSON analytics."""
    plotly_offline = import_chart_dep("plotly.offline")
    plotly_version = str(getattr(plotly_offline, "get_plotlyjs_version", lambda: "3.0.1")())
    colors = {res.name: _color_for(idx) for idx, res in enumerate(comparison.results)}

    charts_html = _build_charts_stack_html(comparison, colors, plotly_version=plotly_version)
    document = _build_html_document(comparison, colors, charts_html)

    dest = output_path.expanduser()
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(document, encoding="utf-8")
    sys.stderr.write(f"Wrote HTML report to {dest}\n")
    return dest


def _build_html_document(
    comparison: Comparison,
    colors: dict[str, str],
    charts_html: str,
) -> str:
    unit = f"{comparison.currency} (Real)" if comparison.real else comparison.currency
    bar_freq = _comparison_bar_frequency(comparison)
    freq_note = f", {_bar_freq_adjective(bar_freq)}" if bar_freq != "daily" else ""
    bench_note = f", Benchmark: {comparison.benchmark}" if comparison.benchmark else ""
    rf_val = next(
        (
            r.execution.risk_free_rate
            for r in comparison.results
            if r.execution and r.execution.risk_free_rate
        ),
        None,
    )
    rf_note = f", RF: {rf_val}" if rf_val else ""
    warnings_html = _format_warnings_html(comparison)
    provenance_html = _format_provenance_html(comparison)
    badges_html = _format_strategy_badges(comparison, colors)

    if len(comparison.results) <= 4:
        body_html = _build_split_body(comparison, colors, charts_html)
    else:
        body_html = _build_wide_body(comparison, colors, charts_html)

    return (
        "<!doctype html>\n"
        '<html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        "<title>Doyaji Backtest Tear-Sheet</title>"
        f"<style>{_REPORT_CSS}</style></head><body>"
        '<header class="top">'
        '<div class="title-row">'
        "<h1>Doyaji Backtest Tear-Sheet</h1>"
        f'<p class="meta">{comparison.start} to {comparison.end} '
        f"({comparison.days:,} days{html.escape(freq_note)}, {html.escape(unit)}"
        f"{html.escape(bench_note)}{html.escape(rf_note)})</p>"
        "</div>"
        f"{badges_html}"
        "</header>"
        f"{warnings_html}"
        f"{body_html}"
        f"<footer>{provenance_html}</footer>"
        "</body></html>\n"
    )


def _build_split_body(
    comparison: Comparison,
    colors: dict[str, str],
    charts_html: str,
) -> str:
    primary_sections = [
        _build_weights_block(comparison, colors),
        _build_sidebar_metrics_table(comparison, colors),
    ]
    primary_inner = "".join(section for section in primary_sections if section)
    primary_html = f'<div class="side-primary">{primary_inner}</div>' if primary_inner else ""
    secondary_sections = [
        _build_rolling_table(comparison),
        _build_top_drawdowns_table(comparison),
        _build_eoy_table(comparison, colors),
    ]
    sidebar_html = primary_html + "".join(section for section in secondary_sections if section)
    count = len(comparison.results)
    side_width = 560 if count == 4 else (480 if count == 3 else 420)
    return (
        f'<div class="layout-split" style="--side-w:{side_width}px">'
        f'<div class="main-col">{charts_html}</div>'
        f'<aside class="side-col">{sidebar_html}</aside>'
        "</div>"
    )


def _build_wide_body(
    comparison: Comparison,
    colors: dict[str, str],
    charts_html: str,
) -> str:
    top_tables = "".join(
        f'<section class="wide-block">{tbl}</section>'
        for tbl in (
            _build_execution_table(comparison, colors),
            _build_performance_table(comparison, colors),
            _build_risk_benchmark_table(comparison, colors),
        )
        if tbl
    )
    bottom_tables = "".join(
        f'<section class="wide-block">{tbl}</section>'
        for tbl in (
            _build_rolling_table(comparison),
            _build_top_drawdowns_table(comparison),
        )
        if tbl
    )
    return f'{top_tables}<div class="main-col">{charts_html}</div>{bottom_tables}'


def _build_charts_stack_html(
    comparison: Comparison,
    colors: dict[str, str],
    *,
    plotly_version: str,
) -> str:
    payload, sections = _build_chart_bundle(comparison, colors)
    has_trades = any(bool(st.get("tr")) for st in payload["s"])
    cdn_tag = (
        f'<script charset="utf-8" src="https://cdn.plot.ly/plotly-{plotly_version}.min.js">'
        "</script>"
    )
    payload_json = msgspec.json.encode(payload).decode("utf-8").replace("</", "<\\/")
    script_html = f"{cdn_tag}<script>window._DOYAJI={payload_json};{_REPORT_JS}</script>"

    parts = [_chart_toolbar_html(has_trades=has_trades), *sections, script_html]
    return "".join(part for part in parts if part)


def _build_chart_bundle(
    comparison: Comparison,
    colors: dict[str, str],
) -> tuple[dict[str, Any], list[str]]:
    results = comparison.results
    base_dates = [p.date for p in results[0].series] if results and results[0].series else []
    d0 = base_dates[0].isoformat() if base_dates else None
    dt = [(d - base_dates[0]).days for d in base_dates] if base_dates else []
    date_to_idx = {d: i for i, d in enumerate(base_dates)}

    target_vol = _reference_volatility(comparison)
    has_vm = len(results) >= 2 and target_vol > 0.0
    years = sorted({y for r in results for y in r.summary.yearly})
    rolling_years = _pick_rolling_chart_years(comparison)
    has_risk = len(results) >= 2
    has_dist = any(bool(r.summary.monthly) for r in results)

    strat_entries: list[dict[str, Any]] = []
    vm_summary_rows: list[tuple[str, ...]] = []
    rolling_summary_rows: list[tuple[str, ...]] = []
    rolling_indices: list[int] = []
    shared_rx: list[int] | None = None
    heatmap_cards: list[str] = []
    trade_tickers: dict[str, int] = {}

    for idx, res in enumerate(results):
        color = colors[res.name]
        ret_pcts = [_round_num((p.nav / 1000.0 - 1.0) * 100.0) for p in res.series]
        dd_pcts = [_round_num(p.drawdown * 100.0) for p in res.series]
        entry: dict[str, Any] = {
            "n": res.name,
            "c": color,
            "r": ret_pcts,
            "dd": dd_pcts,
        }

        if has_vm:
            vm_pcts = _vol_matched_returns_pct(res, target_vol)
            entry["vm"] = [_round_num(v) for v in vm_pcts]
            vm_summary_rows.append(_vol_matched_summary_row(res, color, vm_pcts, target_vol))

        if years:
            entry["yr"] = [_round_num(res.summary.yearly.get(y, 0.0) * 100.0) for y in years]

        if rolling_years is not None:
            r_idxs, r_vals = _rolling_cagr_indexed(res, rolling_years, date_to_idx)
            if r_idxs:
                if shared_rx is None:
                    shared_rx = r_idxs
                elif r_idxs != shared_rx:
                    entry["rx"] = r_idxs
                entry["rc"] = [_round_num(v) for v in r_vals]
                arr = np.asarray(r_vals, dtype=np.float64) / 100.0
                rolling_indices.append(idx)
                rolling_summary_rows.append(
                    (
                        _strategy_cell(res.name, color),
                        html.escape(fmt_pct(float(np.min(arr)))),
                        html.escape(fmt_pct(float(np.percentile(arr, 10)))),
                        html.escape(fmt_pct(float(np.median(arr)))),
                        html.escape(fmt_pct(float(np.max(arr)))),
                        html.escape(_fmt_rate(float(np.mean(arr < 0.0)))),
                    )
                )

        if has_risk:
            s = res.summary
            hover = (
                f"<b>{html.escape(res.name)}</b><br>"
                f"CAGR: {fmt_pct(s.cagr)}<br>"
                f"Volatility: {_fmt_rate(s.volatility)}<br>"
                f"MDD: {fmt_pct(s.mdd.depth)}<br>"
                f"Sharpe: {s.sharpe:.2f} | Sortino: {s.sortino:.2f}"
            )
            entry["rk"] = [_round_num(s.volatility * 100.0), _round_num(s.cagr * 100.0), hover]

        if res.summary.monthly:
            hm_data = _monthly_heatmap_data(res)
            entry["hm"] = hm_data
            hm_card = f'<div id="doyaji-hm-{idx}"></div>' + _monthly_avg_summary_table(res)
            heatmap_cards.append(_wrap_chart(hm_card, strategy_idx=idx))

        compact_trades = _compact_trades(res.trades, date_to_idx, trade_tickers)
        if compact_trades:
            entry["tr"] = compact_trades

        strat_entries.append(entry)

    yearly_mean: float | None = None
    if len(results) == 1 and results[0].summary.yearly:
        vals = list(results[0].summary.yearly.values())
        yearly_mean = round((sum(vals) / len(vals)) * 100.0, 2)

    rr_bounds: list[float] | None = None
    if has_risk:
        vols = [r.summary.volatility * 100.0 for r in results]
        cagrs = [r.summary.cagr * 100.0 for r in results]
        rr_bounds = [
            round(max(max(vols, default=10.0) * 1.18, 5.0), 2),
            round(min(0.0, min(cagrs, default=0.0) * 1.15), 2),
            round(max(max(cagrs, default=10.0) * 1.22, 5.0), 2),
        ]

    corr_data, corr_card = _build_correlation_bundle(comparison)
    rolling_title = (
        f"Rolling {rolling_years}-Year CAGR (%)"
        if rolling_years is not None and rolling_summary_rows
        else None
    )

    payload: dict[str, Any] = {
        "d0": d0,
        "dt": dt,
        "tk": list(trade_tickers.keys()),
        "s": strat_entries,
        "vm": has_vm,
        "yrs": years,
        "ym": yearly_mean,
        "rt": rolling_title,
        "rx": shared_rx,
        "rr": rr_bounds,
        "cr": corr_data,
    }

    sections = _build_chart_cards(
        comparison,
        colors,
        has_vm=has_vm,
        vm_summary_rows=vm_summary_rows,
        has_years=bool(years),
        rolling_summary_rows=rolling_summary_rows,
        rolling_indices=rolling_indices,
        has_risk=has_risk,
        has_dist=has_dist,
        heatmap_cards=heatmap_cards,
        corr_card=corr_card,
    )
    return payload, sections


def _build_chart_cards(
    comparison: Comparison,
    colors: dict[str, str],
    *,
    has_vm: bool,
    vm_summary_rows: Sequence[tuple[str, ...]],
    has_years: bool,
    rolling_summary_rows: Sequence[tuple[str, ...]],
    rolling_indices: Sequence[int],
    has_risk: bool,
    has_dist: bool,
    heatmap_cards: Sequence[str],
    corr_card: str,
) -> list[str]:
    results = comparison.results
    all_idxs = range(len(results))
    cards: list[str] = []

    returns_summary = _chart_summary_table(
        ("Strategy", "Total Return", "CAGR", "TWRR", "XIRR", "Final Equity"),
        [
            (
                _strategy_cell(r.name, colors[r.name]),
                html.escape(fmt_pct(r.summary.total_return)),
                html.escape(fmt_pct(r.summary.cagr)),
                html.escape(fmt_pct(r.summary.twrr)),
                html.escape(fmt_pct(r.summary.xirr)),
                html.escape(f"{r.final_equity:,.0f}"),
            )
            for r in results
        ],
        strategy_indices=all_idxs,
    )
    cards.append(_wrap_chart('<div id="doyaji-returns-chart"></div>' + returns_summary))

    if has_vm:
        vm_summary = _chart_summary_table(
            ("Strategy", "Raw Vol", "Target Vol", "Scale", "Matched Return", "Matched CAGR"),
            vm_summary_rows,
            strategy_indices=all_idxs,
        )
        cards.append(_wrap_chart('<div id="doyaji-vol-matched-chart"></div>' + vm_summary))

    dd_summary = _chart_summary_table(
        ("Strategy", "Max Drawdown", "Peak", "Recovery", "Avg DD", "Longest DD"),
        [
            (
                _strategy_cell(r.name, colors[r.name]),
                html.escape(fmt_pct(r.summary.mdd.depth)),
                html.escape(r.summary.mdd.peak.isoformat()),
                html.escape(
                    f"{r.summary.mdd.recovery_days}d"
                    if r.summary.mdd.recovery_days is not None
                    else "Open"
                ),
                html.escape(fmt_pct(r.summary.avg_drawdown)),
                html.escape(f"{r.summary.longest_drawdown_days}d"),
            )
            for r in results
        ],
        strategy_indices=all_idxs,
    )
    cards.append(_wrap_chart('<div id="doyaji-drawdown-chart"></div>' + dd_summary))

    if has_years:
        yearly_rows: list[tuple[str, ...]] = []
        for res in results:
            vals = list(res.summary.yearly.values())
            avg_y = (sum(vals) / len(vals)) if vals else None
            yearly_rows.append(
                (
                    _strategy_cell(res.name, colors[res.name]),
                    html.escape(_fmt_rate(res.summary.yearly_win_rate)),
                    html.escape(fmt_pct(res.summary.best_year)),
                    html.escape(fmt_pct(res.summary.worst_year)),
                    html.escape(fmt_pct(avg_y)),
                )
            )
        yearly_summary = _chart_summary_table(
            ("Strategy", "Win Years", "Best Year", "Worst Year", "Avg Yearly"),
            yearly_rows,
            strategy_indices=all_idxs,
        )
        cards.append(_wrap_chart('<div id="doyaji-yearly-chart"></div>' + yearly_summary))

    if rolling_summary_rows:
        rolling_summary = _chart_summary_table(
            ("Strategy", "Min CAGR", "P10 CAGR", "Median CAGR", "Max CAGR", "Loss Prob"),
            rolling_summary_rows,
            strategy_indices=rolling_indices,
        )
        cards.append(_wrap_chart('<div id="doyaji-rolling-chart"></div>' + rolling_summary))

    if has_risk:
        risk_summary = _chart_summary_table(
            ("Strategy", "CAGR", "Volatility", "Sharpe", "Sortino", "Calmar"),
            [
                (
                    _strategy_cell(r.name, colors[r.name]),
                    html.escape(fmt_pct(r.summary.cagr)),
                    html.escape(_fmt_rate(r.summary.volatility)),
                    html.escape(f"{r.summary.sharpe:.2f}"),
                    html.escape(f"{r.summary.sortino:.2f}"),
                    html.escape(fmt_num(r.summary.calmar)),
                )
                for r in results
            ],
            strategy_indices=all_idxs,
        )
        cards.append(_wrap_chart('<div id="doyaji-risk-return-chart"></div>' + risk_summary))

    if has_dist:
        dist_rows: list[tuple[str, ...]] = []
        for res in results:
            vals = list(res.summary.monthly.values())
            avg_m = (sum(vals) / len(vals)) if vals else None
            dist_rows.append(
                (
                    _strategy_cell(res.name, colors[res.name]),
                    html.escape(_fmt_rate(res.summary.monthly_win_rate)),
                    html.escape(fmt_pct(res.summary.best_month)),
                    html.escape(fmt_pct(res.summary.worst_month)),
                    html.escape(fmt_pct(avg_m)),
                    html.escape(fmt_num(res.summary.skew)),
                    html.escape(fmt_num(res.summary.kurtosis)),
                )
            )
        dist_summary = _chart_summary_table(
            (
                "Strategy",
                "Win Months",
                "Best Month",
                "Worst Month",
                "Avg Monthly",
                "Skew",
                "Kurtosis",
            ),
            dist_rows,
            strategy_indices=all_idxs,
        )
        cards.append(_wrap_chart('<div id="doyaji-monthly-dist-chart"></div>' + dist_summary))

    cards.extend(heatmap_cards)
    if corr_card:
        cards.append(corr_card)
    return cards


def _chart_toolbar_html(*, has_trades: bool) -> str:
    trades_group = (
        '<div class="ctrl-group">'
        "<span>Markers</span>"
        '<div class="seg" role="group" aria-label="Trades">'
        '<button type="button" class="active" onclick="doyajiTrades(this,false)">'
        "Trades: Off</button>"
        '<button type="button" onclick="doyajiTrades(this,true)">Trades: On</button>'
        "</div></div>"
        if has_trades
        else ""
    )
    return (
        '<div class="chart-toolbar">'
        '<div class="ctrl-group">'
        "<span>Scale</span>"
        '<div class="seg" role="group" aria-label="Scale">'
        '<button type="button" class="active" onclick="doyajiScale(this,\'linear\')">'
        "Linear</button>"
        '<button type="button" onclick="doyajiScale(this,\'log\')">Log</button>'
        "</div></div>"
        f"{trades_group}"
        "</div>"
    )


def _compact_trades(
    trades: Sequence[Trade],
    date_to_idx: dict[datetime.date, int],
    ticker_ids: dict[str, int],
) -> list[list[Any]]:
    by_date: dict[datetime.date, list[Trade]] = {}
    for trade in trades:
        if trade.date in date_to_idx:
            by_date.setdefault(trade.date, []).append(trade)

    compact: list[list[Any]] = []
    for trade_date in sorted(by_date):
        day_trades = by_date[trade_date]
        sides = {t.side for t in day_trades}
        kind = "rebalance" if len(sides) > 1 else next(iter(sides))
        legs: list[list[Any]] = []
        for t in day_trades[:6]:
            tid = ticker_ids.setdefault(t.ticker, len(ticker_ids))
            legs.append(
                [
                    tid,
                    _round_num(t.shares),
                    _round_num(t.price),
                    1 if t.side == "sell" else 0,
                ]
            )
        entry: list[Any] = [date_to_idx[trade_date], _KIND_TO_ID[kind], legs]
        if len(day_trades) > 6:
            entry.append(len(day_trades) - 6)
        compact.append(entry)
    return compact


def _vol_matched_summary_row(
    res: Result,
    color: str,
    vm_pcts: Sequence[float],
    target_vol: float,
) -> tuple[str, ...]:
    raw_vol = res.summary.volatility
    scale = (target_vol / raw_vol) if raw_vol > 0.0 else 1.0
    matched_ret = (vm_pcts[-1] / 100.0) if vm_pcts else 0.0
    growth = 1.0 + matched_ret
    matched_cagr = (growth ** (365.0 / res.days) - 1.0) if res.days > 0 and growth > 0.0 else 0.0
    return (
        _strategy_cell(res.name, color),
        html.escape(_fmt_rate(raw_vol)),
        html.escape(_fmt_rate(target_vol)),
        html.escape(f"{scale:.2f}x"),
        html.escape(fmt_pct(matched_ret)),
        html.escape(fmt_pct(matched_cagr)),
    )


def _reference_volatility(comparison: Comparison) -> float:
    if comparison.benchmark:
        bench_upper = comparison.benchmark.upper()
        for res in comparison.results:
            if res.name.upper() == bench_upper and res.summary.volatility > 0.0:
                return res.summary.volatility
    return max((r.summary.volatility for r in comparison.results), default=0.0)


def _vol_matched_returns_pct(res: Result, target_vol: float) -> list[float]:
    if not res.series:
        return []
    vol = res.summary.volatility
    scale = (target_vol / vol) if vol > 0.0 else 1.0
    compounded = 1.0
    out = [0.0]
    for i in range(1, len(res.series)):
        prev_nav = res.series[i - 1].nav
        cur_nav = res.series[i].nav
        daily_ret = (cur_nav / prev_nav - 1.0) if prev_nav > 0.0 else 0.0
        scaled = max(-0.999, daily_ret * scale)
        compounded *= 1.0 + scaled
        out.append((compounded - 1.0) * 100.0)
    return out


def _pick_rolling_chart_years(comparison: Comparison) -> int | None:
    configured = sorted({rs.years for r in comparison.results for rs in r.summary.rolling.values()})
    if 3 in configured:
        return 3
    if configured:
        return configured[0]
    if comparison.days >= 365 * 3 + 180:
        return 3
    if comparison.days >= 365 + 180:
        return 1
    return None


def _rolling_cagr_indexed(
    res: Result,
    years: int,
    date_to_idx: dict[datetime.date, int],
) -> tuple[list[int], list[float]]:
    if len(res.series) < 2:
        return [], []
    dates = [p.date for p in res.series]
    navs = [p.nav for p in res.series]
    idxs: list[int] = []
    ys: list[float] = []
    n = len(dates)

    for i in range(n):
        target = _shift_years(dates[i], years)
        j = bisect_left(dates, target, lo=i + 1)
        if j >= n:
            break
        days = (dates[j] - dates[i]).days
        if days > 0 and navs[i] > 0.0 and navs[j] > 0.0:
            cagr = (navs[j] / navs[i]) ** (365.0 / days) - 1.0
            idxs.append(date_to_idx.get(dates[j], j))
            ys.append(cagr * 100.0)
    return idxs, ys


def _shift_years(day: datetime.date, years: int) -> datetime.date:
    try:
        return day.replace(year=day.year + years)
    except ValueError:
        return day.replace(year=day.year + years, day=28)


def _monthly_heatmap_data(res: Result) -> dict[str, Any]:
    years = sorted({int(k[:4]) for k in res.summary.monthly})
    z_rows: list[list[int | float | None]] = []
    for year in years:
        z_row: list[int | float | None] = []
        for month in range(1, 13):
            val = res.summary.monthly.get(f"{year:04d}-{month:02d}")
            z_row.append(None if val is None else _round_num(val * 100.0))
        z_rows.append(z_row)
    return {"y": [str(y) for y in years], "z": z_rows}


def _monthly_avg_summary_table(res: Result) -> str:
    avgs: list[str] = ["Avg"]
    for month in range(1, 13):
        suffix = f"-{month:02d}"
        vals = [v for k, v in res.summary.monthly.items() if k.endswith(suffix)]
        avg_val = (sum(vals) / len(vals)) if vals else None
        avgs.append(html.escape(f"{avg_val * 100:+.1f}%" if avg_val is not None else "-"))
    return _chart_summary_table(("Month", *_MONTH_LABELS), [tuple(avgs)])


def _build_correlation_bundle(comparison: Comparison) -> tuple[dict[str, Any] | None, str]:
    corr = comparison.correlations
    if len(corr) < 2:
        return None, ""

    tickers = list(corr.keys())
    z = [[_round_num(corr[r][c], 3) for c in tickers] for r in tickers]
    bar_freq = _comparison_bar_frequency(comparison)
    corr_title = (
        f"Asset {_bar_freq_adjective(bar_freq)} Return Correlation Matrix"
        if bar_freq in {"daily", "weekly", "monthly"}
        else "Asset Return Correlation Matrix"
    )
    data = {"t": tickers, "z": z, "title": corr_title}

    pairs = [
        (corr[tickers[i]][tickers[j]], f"{tickers[i]} / {tickers[j]}")
        for i in range(len(tickers))
        for j in range(i + 1, len(tickers))
    ]
    summary_html = ""
    if pairs:
        lowest_val, lowest_pair = min(pairs, key=lambda p: p[0])
        highest_val, highest_pair = max(pairs, key=lambda p: p[0])
        avg_corr = sum(p[0] for p in pairs) / len(pairs)
        summary_html = _chart_summary_table(
            ("Lowest Pair", "Highest Pair", "Average Pairwise r"),
            [
                (
                    html.escape(f"{lowest_pair} ({lowest_val:.2f})"),
                    html.escape(f"{highest_pair} ({highest_val:.2f})"),
                    html.escape(f"{avg_corr:.2f}"),
                )
            ],
        )
    card = _wrap_chart('<div id="doyaji-corr-chart"></div>' + summary_html)
    return data, card


def _build_sidebar_metrics_table(comparison: Comparison, colors: dict[str, str]) -> str:
    results = comparison.results
    has_bench = any(r.summary.beta is not None for r in results)
    has_exec = any(r.execution is not None for r in results)
    bar_freq = _comparison_bar_frequency(comparison)
    freq_adj = _bar_freq_adjective(bar_freq)
    period_rows = _period_win_best_rows(results, bar_freq)

    groups: list[list[tuple[str, list[str]]]] = [
        [
            ("Initial Capital", [f"{r.initial_capital:,.0f}" for r in results]),
            ("Net Contributed", [f"{r.net_contributed:,.0f}" for r in results]),
            ("Final Equity", [f"{r.final_equity:,.0f}" for r in results]),
        ],
        [
            ("Total Return", [fmt_pct(r.summary.total_return) for r in results]),
            ("CAGR", [fmt_pct(r.summary.cagr) for r in results]),
            ("TWRR", [fmt_pct(r.summary.twrr) for r in results]),
            ("XIRR", [fmt_pct(r.summary.xirr) for r in results]),
            ("Modified Dietz", [fmt_pct(r.summary.dietz) for r in results]),
        ],
        [
            ("Sharpe", [f"{r.summary.sharpe:.2f}" for r in results]),
            ("Sortino", [f"{r.summary.sortino:.2f}" for r in results]),
            ("Calmar", [fmt_num(r.summary.calmar) for r in results]),
        ],
        [
            ("Max Drawdown", [fmt_pct(r.summary.mdd.depth) for r in results]),
            (
                "MDD Recovery",
                [
                    f"{r.summary.mdd.recovery_days}d"
                    if r.summary.mdd.recovery_days is not None
                    else "Open"
                    for r in results
                ],
            ),
            ("Avg Drawdown", [fmt_pct(r.summary.avg_drawdown) for r in results]),
            ("Avg DD Days", [f"{r.summary.avg_drawdown_days:.0f}d" for r in results]),
            ("Longest DD Days", [f"{r.summary.longest_drawdown_days}d" for r in results]),
            ("Volatility (ann.)", [_fmt_rate(r.summary.volatility) for r in results]),
        ],
        [
            (f"{freq_adj} VaR (95%)", [fmt_pct(r.summary.var_95) for r in results]),
            (f"{freq_adj} CVaR (95%)", [fmt_pct(r.summary.cvar_95) for r in results]),
            ("Profit Factor", [fmt_num(r.summary.profit_factor) for r in results]),
            ("Payoff Ratio", [fmt_num(r.summary.payoff_ratio) for r in results]),
            ("Skew", [fmt_num(r.summary.skew) for r in results]),
            ("Kurtosis", [fmt_num(r.summary.kurtosis) for r in results]),
        ],
        period_rows,
    ]

    if has_bench:
        groups.append(
            [
                ("Beta", [fmt_num(r.summary.beta) for r in results]),
                ("Correlation", [fmt_num(r.summary.correlation) for r in results]),
                ("Alpha (ann.)", [fmt_pct(r.summary.alpha) for r in results]),
                ("Tracking Error", [_fmt_rate(r.summary.tracking_error) for r in results]),
                ("Info Ratio", [fmt_num(r.summary.information_ratio) for r in results]),
                ("Upside Capture", [_fmt_capture(r.summary.upside_capture) for r in results]),
                ("Downside Capture", [_fmt_capture(r.summary.downside_capture) for r in results]),
            ]
        )

    if has_exec:
        groups.append(
            [
                ("Rebalance", [_fmt_rebalance(r) for r in results]),
                ("Trades", [str(r.execution.trade_count) if r.execution else "-" for r in results]),
                (
                    "Total Fees",
                    [f"{r.execution.total_fees:,.2f}" if r.execution else "-" for r in results],
                ),
                (
                    "Turnover / yr",
                    [
                        _fmt_rate(r.execution.annual_turnover) if r.execution else "-"
                        for r in results
                    ],
                ),
            ]
        )

    header_cells = ["<th>Metric</th>"]
    for res in results:
        dot = _swatch_html(colors[res.name])
        header_cells.append(f"<th>{dot} {html.escape(res.name)}</th>")

    colspan = len(results) + 1
    body_rows: list[str] = []
    for idx, group in enumerate(groups):
        if idx > 0:
            body_rows.append(f'<tr class="sep"><td colspan="{colspan}"></td></tr>')
        for label, values in group:
            cells = "".join(f"<td>{html.escape(v)}</td>" for v in values)
            body_rows.append(f"<tr><td>{html.escape(label)}</td>{cells}</tr>")

    return (
        "<div><h2>Key Performance Metrics</h2>"
        '<div class="tbl-wrap"><table>'
        f"<thead><tr>{''.join(header_cells)}</tr></thead>"
        f"<tbody>{''.join(body_rows)}</tbody>"
        "</table></div></div>"
    )


def _build_eoy_table(comparison: Comparison, colors: dict[str, str]) -> str:
    years = sorted({y for r in comparison.results for y in r.summary.yearly})
    if not years:
        return ""

    header_cells = ["<th>Year</th>"]
    for res in comparison.results:
        header_cells.append(f"<th>{_swatch_html(colors[res.name])} {html.escape(res.name)}</th>")

    rows: list[str] = []
    for year in years:
        vals = "".join(
            f"<td>{html.escape(fmt_pct(r.summary.yearly.get(year)))}</td>"
            for r in comparison.results
        )
        rows.append(f"<tr><td>{html.escape(year)}</td>{vals}</tr>")

    return (
        "<div><h2>EOY Returns</h2>"
        '<div class="tbl-wrap"><table>'
        f"<thead><tr>{''.join(header_cells)}</tr></thead>"
        f"<tbody>{''.join(rows)}</tbody>"
        "</table></div></div>"
    )


def _build_weights_block(comparison: Comparison, colors: dict[str, str]) -> str:
    items: list[str] = []
    for res in comparison.results:
        ex = res.execution
        if ex is None:
            continue
        weights_txt = (
            ", ".join(f"{k} {v * 100:.1f}%" for k, v in ex.target_weights.items())
            if ex.target_weights
            else "Custom strategy"
        )
        shares = "Fractional" if ex.fractional else "Integer"
        fees = f"{ex.fee_bps:g}/{ex.slippage_bps:g} bps"
        extras = [shares, fees, _fmt_execution(ex.execution)]
        if ex.warmup_days > 0:
            extras.append(f"Warmup {ex.warmup_days}d")
        if ex.cash_yield:
            extras.append(f"Cash {ex.cash_yield}")
        items.append(
            f'<li><span class="kv-name">{_swatch_html(colors[res.name])}'
            f"{html.escape(res.name)}</span><br>"
            f"{html.escape(weights_txt)} | {html.escape(' | '.join(extras))}</li>"
        )
    if not items:
        return ""
    return (
        f'<div><h2>Strategy Configuration</h2><ul class="weights-list">{"".join(items)}</ul></div>'
    )


def _build_performance_table(comparison: Comparison, colors: dict[str, str]) -> str:
    headers = (
        "Strategy",
        "Initial",
        "Contributed",
        "Final",
        "Total",
        "CAGR",
        "TWRR",
        "XIRR",
        "Dietz",
        "Sharpe",
        "Sortino",
        "Calmar",
    )
    rows = [
        (
            _strategy_cell(r.name, colors[r.name]),
            html.escape(f"{r.initial_capital:,.0f}"),
            html.escape(f"{r.net_contributed:,.0f}"),
            html.escape(f"{r.final_equity:,.0f}"),
            html.escape(fmt_pct(r.summary.total_return)),
            html.escape(fmt_pct(r.summary.cagr)),
            html.escape(fmt_pct(r.summary.twrr)),
            html.escape(fmt_pct(r.summary.xirr)),
            html.escape(fmt_pct(r.summary.dietz)),
            html.escape(f"{r.summary.sharpe:.2f}"),
            html.escape(f"{r.summary.sortino:.2f}"),
            html.escape(fmt_num(r.summary.calmar)),
        )
        for r in comparison.results
    ]
    return _raw_html_table("Performance Summary", headers, rows)


def _build_risk_benchmark_table(comparison: Comparison, colors: dict[str, str]) -> str:
    has_bench = any(r.summary.beta is not None for r in comparison.results)
    base_headers = (
        "Strategy",
        "MDD",
        "MDD Recov",
        "Avg DD",
        "Vol",
        "VaR 95%",
        "CVaR 95%",
        "In Mkt",
        "Win (M)",
        "PF",
        "Best Y",
        "Worst Y",
    )
    headers = (
        (*base_headers, "Beta", "Corr", "Alpha", "Up Cap", "Down Cap", "Track Err", "Info Ratio")
        if has_bench
        else base_headers
    )

    rows: list[tuple[str, ...]] = []
    for r in comparison.results:
        s = r.summary
        recov = f"{s.mdd.recovery_days}d" if s.mdd.recovery_days is not None else "Open"
        base = (
            _strategy_cell(r.name, colors[r.name]),
            html.escape(fmt_pct(s.mdd.depth)),
            html.escape(recov),
            html.escape(fmt_pct(s.avg_drawdown)),
            html.escape(_fmt_rate(s.volatility)),
            html.escape(fmt_pct(s.var_95)),
            html.escape(fmt_pct(s.cvar_95)),
            html.escape(_fmt_rate(s.time_in_market)),
            html.escape(_fmt_rate(s.monthly_win_rate)),
            html.escape(fmt_num(s.profit_factor)),
            html.escape(fmt_pct(s.best_year)),
            html.escape(fmt_pct(s.worst_year)),
        )
        if has_bench:
            rows.append(
                (
                    *base,
                    html.escape(fmt_num(s.beta)),
                    html.escape(fmt_num(s.correlation)),
                    html.escape(fmt_pct(s.alpha)),
                    html.escape(_fmt_capture(s.upside_capture)),
                    html.escape(_fmt_capture(s.downside_capture)),
                    html.escape(_fmt_rate(s.tracking_error)),
                    html.escape(fmt_num(s.information_ratio)),
                )
            )
        else:
            rows.append(base)
    return _raw_html_table("Risk, Tail & Benchmark Metrics", headers, rows)


def _build_execution_table(comparison: Comparison, colors: dict[str, str]) -> str:
    rows: list[tuple[str, ...]] = []
    for r in comparison.results:
        ex = r.execution
        if ex is None:
            continue
        weights_txt = (
            ", ".join(f"{k}:{v * 100:.1f}%" for k, v in ex.target_weights.items())
            if ex.target_weights
            else "Custom"
        )
        rows.append(
            (
                _strategy_cell(r.name, colors[r.name]),
                html.escape(weights_txt),
                html.escape(_fmt_rebalance(r)),
                html.escape(_fmt_execution(ex.execution)),
                html.escape("Fractional" if ex.fractional else "Integer"),
                html.escape(f"{ex.fee_bps:g} / {ex.slippage_bps:g} bps"),
                html.escape(ex.cash_yield or "0%"),
                html.escape(str(ex.trade_count)),
                html.escape(f"{ex.total_fees:,.2f}"),
                html.escape(_fmt_rate(ex.annual_turnover)),
            )
        )
    if not rows:
        return ""
    return _raw_html_table(
        "Strategy Configuration & Execution",
        (
            "Strategy",
            "Weights",
            "Rebalance",
            "Fill",
            "Shares",
            "Fee / Slip",
            "Cash Yield",
            "Trades",
            "Fees",
            "Turnover/y",
        ),
        rows,
    )


def _build_rolling_table(comparison: Comparison) -> str:
    rows = rolling_rows(comparison)
    if not rows:
        return ""
    return _html_table(
        "Rolling Window Risk",
        ("Strategy", "Win", "N", "Min", "P10", "Med", "Loss%"),
        rows,
    )


def _build_top_drawdowns_table(comparison: Comparison) -> str:
    rows: list[tuple[str, ...]] = []
    for r in comparison.results:
        for rank, dd in enumerate(r.summary.top_drawdowns, start=1):
            rows.append(
                (
                    r.name,
                    f"#{rank}",
                    fmt_pct(dd.depth),
                    dd.peak.isoformat(),
                    dd.recovery.isoformat() if dd.recovery else "Open",
                    f"{dd.recovery_days}d" if dd.recovery_days is not None else "-",
                )
            )
    if not rows:
        return ""
    return _html_table(
        "Worst Drawdowns (Top 5)",
        ("Strategy", "#", "Depth", "Peak", "Recovery", "Days"),
        rows,
    )


def _round_num(value: float, digits: int = 2) -> int | float:
    rounded = round(float(value), digits)
    if rounded == 0.0:
        return 0
    return int(rounded) if rounded.is_integer() else rounded


def _color_for(index: int) -> str:
    return _PALETTE[index % len(_PALETTE)]


def _swatch_html(color: str) -> str:
    return f'<span class="swatch" style="background:{color}"></span>'


def _strategy_cell(name: str, color: str) -> str:
    return f'<span class="kv-name">{_swatch_html(color)}{html.escape(name)}</span>'


def _format_strategy_badges(comparison: Comparison, colors: dict[str, str]) -> str:
    items = [
        f'<span class="badge">{_swatch_html(colors[r.name])}{html.escape(r.name)}</span>'
        for r in comparison.results
    ]
    return f'<div class="badges">{"".join(items)}</div>'


def _comparison_bar_frequency(comparison: Comparison) -> str:
    return comparison.results[0].summary.bar_frequency if comparison.results else "daily"


def _bar_freq_adjective(bar_freq: str) -> str:
    labels = {
        "daily": "Daily",
        "weekly": "Weekly",
        "monthly": "Monthly",
        "quarterly": "Quarterly",
        "yearly": "Yearly",
    }
    return labels.get(bar_freq, "Bar")


def _period_win_best_rows(
    results: Sequence[Result],
    bar_freq: str,
) -> list[tuple[str, list[str]]]:
    rows: list[tuple[str, list[str]]] = [
        ("Time in Market", [_fmt_rate(r.summary.time_in_market) for r in results]),
    ]
    if bar_freq == "daily":
        rows.extend(
            [
                ("Win Days", [_fmt_rate(r.summary.daily_win_rate) for r in results]),
                ("Win Months", [_fmt_rate(r.summary.monthly_win_rate) for r in results]),
                ("Win Years", [_fmt_rate(r.summary.yearly_win_rate) for r in results]),
                ("Best Day", [fmt_pct(r.summary.best_day) for r in results]),
                ("Worst Day", [fmt_pct(r.summary.worst_day) for r in results]),
                ("Best Month", [fmt_pct(r.summary.best_month) for r in results]),
                ("Worst Month", [fmt_pct(r.summary.worst_month) for r in results]),
                ("Best Year", [fmt_pct(r.summary.best_year) for r in results]),
                ("Worst Year", [fmt_pct(r.summary.worst_year) for r in results]),
            ]
        )
        return rows
    if bar_freq == "monthly":
        rows.extend(
            [
                ("Win Months", [_fmt_rate(r.summary.monthly_win_rate) for r in results]),
                ("Win Years", [_fmt_rate(r.summary.yearly_win_rate) for r in results]),
                ("Best Month", [fmt_pct(r.summary.best_month) for r in results]),
                ("Worst Month", [fmt_pct(r.summary.worst_month) for r in results]),
                ("Best Year", [fmt_pct(r.summary.best_year) for r in results]),
                ("Worst Year", [fmt_pct(r.summary.worst_year) for r in results]),
            ]
        )
        return rows
    if bar_freq == "yearly":
        rows.extend(
            [
                ("Win Years", [_fmt_rate(r.summary.yearly_win_rate) for r in results]),
                ("Best Year", [fmt_pct(r.summary.best_year) for r in results]),
                ("Worst Year", [fmt_pct(r.summary.worst_year) for r in results]),
            ]
        )
        return rows

    bar_plural = "Weeks" if bar_freq == "weekly" else "Bars"
    bar_singular = "Week" if bar_freq == "weekly" else "Bar"
    rows.extend(
        [
            (f"Win {bar_plural}", [_fmt_rate(r.summary.daily_win_rate) for r in results]),
            ("Win Months", [_fmt_rate(r.summary.monthly_win_rate) for r in results]),
            ("Win Years", [_fmt_rate(r.summary.yearly_win_rate) for r in results]),
            (f"Best {bar_singular}", [fmt_pct(r.summary.best_day) for r in results]),
            (f"Worst {bar_singular}", [fmt_pct(r.summary.worst_day) for r in results]),
            ("Best Month", [fmt_pct(r.summary.best_month) for r in results]),
            ("Worst Month", [fmt_pct(r.summary.worst_month) for r in results]),
            ("Best Year", [fmt_pct(r.summary.best_year) for r in results]),
            ("Worst Year", [fmt_pct(r.summary.worst_year) for r in results]),
        ]
    )
    return rows


def _fmt_rate(value: float | None) -> str:
    if value is None:
        return "-"
    return f"{value * 100:.2f}%"


def _fmt_capture(value: float | None) -> str:
    if value is None:
        return "-"
    return f"{value * 100:.1f}%"


def _fmt_execution(mode: str) -> str:
    return "Next Close" if mode == "next_close" else "Close"


def _fmt_rebalance(result: Result) -> str:
    ex = result.execution
    if ex is None:
        return "-"
    label = ex.rebalance or "custom"
    if ex.drift_band is not None:
        label += f" ({ex.drift_band * 100:.0f}% band)"
    return label


def _wrap_chart(chart_html: str, *, strategy_idx: int | None = None) -> str:
    if not chart_html:
        return ""
    attr = f' data-strategy-idx="{strategy_idx}"' if strategy_idx is not None else ""
    return f'<div class="chart-card"{attr}>{chart_html}</div>'


def _chart_summary_table(
    headers: Sequence[str],
    rows: Sequence[Sequence[str]],
    *,
    strategy_indices: Sequence[int] | None = None,
) -> str:
    th = "".join(f"<th>{html.escape(h)}</th>" for h in headers)
    tr_parts: list[str] = []
    for row_idx, row in enumerate(rows):
        cells = "".join(f"<td>{c}</td>" for c in row)
        if strategy_indices is not None and row_idx < len(strategy_indices):
            s_idx = strategy_indices[row_idx]
            tr_parts.append(
                f'<tr class="strat-row" data-strategy-row="{s_idx}" role="button" tabindex="0" '
                f'aria-pressed="true" title="Click to show or hide strategy on charts" '
                f'onclick="doyajiToggleStrategy({s_idx})" '
                f"onkeydown=\"if(event.key==='Enter'||event.key===' ')"
                f'{{event.preventDefault();doyajiToggleStrategy({s_idx});}}">{cells}</tr>'
            )
        else:
            tr_parts.append(f"<tr>{cells}</tr>")
    return (
        '<div class="chart-summary"><div class="tbl-wrap">'
        f"<table><thead><tr>{th}</tr></thead><tbody>{''.join(tr_parts)}</tbody></table>"
        "</div></div>"
    )


def _html_table(
    title: str,
    headers: Sequence[str],
    rows: Sequence[Sequence[str]],
) -> str:
    escaped_rows = [[html.escape(c) for c in row] for row in rows]
    return _raw_html_table(title, headers, escaped_rows)


def _raw_html_table(
    title: str,
    headers: Sequence[str],
    rows: Sequence[Sequence[str]],
) -> str:
    th = "".join(f"<th>{html.escape(h)}</th>" for h in headers)
    tr = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in row) + "</tr>" for row in rows)
    return (
        f"<div><h2>{html.escape(title)}</h2>"
        f'<div class="tbl-wrap"><table><thead><tr>{th}</tr></thead>'
        f"<tbody>{tr}</tbody></table></div></div>"
    )


def _format_provenance_html(comparison: Comparison) -> str:
    seen: dict[str, list[str]] = {}
    for res in comparison.results:
        for ticker, segs in res.provenance.items():
            if ticker not in seen:
                seen[ticker] = segs
    if not seen:
        return ""
    parts = [
        f"<strong>{html.escape(t)}</strong>: {html.escape(' -> '.join(segs))}"
        for t, segs in sorted(seen.items())
    ]
    return "Data provenance: " + " | ".join(parts)


def _format_warnings_html(comparison: Comparison) -> str:
    items = [f"{r.name}: {w}" for r in comparison.results for w in r.warnings]
    if not items:
        return ""
    joined = "<br>".join(html.escape(i) for i in items)
    return f'<div class="warn">{joined}</div>'
