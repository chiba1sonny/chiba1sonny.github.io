const $ = selector => document.querySelector(selector);
const state = { recovery: 0, ash: 0, traffic: 0 };
const ink = '#000';
const txt = (x,y,s,anchor='middle',color='#000') =>
  `<text x="${x}" y="${y}" text-anchor="${anchor}" fill="${color}">${s}</text>`;
const path = (d,color,width=1,extra='') =>
  `<path d="${d}" stroke="${color}" stroke-width="${width}" fill="none" ${extra}/>`;
const dot = (x,y,r=4,color=ink) => `<circle cx="${x}" cy="${y}" r="${r}" fill="${color}"/>`;
const fmt = n => n.toLocaleString('en-US',{maximumFractionDigits:1});
function render(id, svg, result, description) {
  const chart = $('#' + id + ' svg');
  chart.innerHTML = svg;
  chart.setAttribute('aria-label', description);
  $('#' + id + ' .result').textContent = result;
}
function read(id,unit='') {
  const input = $('#' + id);
  const n = Number(input.value);
  input.nextElementSibling.value = fmt(n) + unit;
  return n;
}
function recovery() {
  const levels = state.recovery ? [.2,.7,.95,1] : [.2,.4,.75,1];
  const points = levels.map((v,i) => [56+120*i,131-v*114]);
  let svg = '<defs><pattern id="shade" width="6" height="6" patternUnits="userSpaceOnUse"><path d="M0 6L6 0" stroke="#000" stroke-width="0.85"/></pattern></defs>';
  [0,50,100].forEach(v => {
    const y = 131-v*1.14;
    svg += path('M56 '+y+'H416','#ccc',1,'stroke-dasharray="4 4"') + txt(46,y+5,v+'%','end');
  });
  const line = points.map(p=>p.join(' ')).join('L');
  svg += '<path d="M56 17L'+line+'Z" fill="url(#shade)"/>' + path('M'+line,ink,3);
  points.forEach(([x,y],i) => {svg += dot(x,y) + txt(x,154,i*10 + (i===3?' d':''));});
  const loss = levels.slice(1).reduce((s,v,i)=>s+10*(1-(levels[i]+v)/2),0);
  render('recovery',svg,'Cumulative service loss · '+loss.toFixed(1)+' days',
    'Service at ten-day intervals: '+levels.map(v=>v*100+'%').join(', '));
}
function water() {
  const q = read('demand',' L/s');
  const junction = 35-.018*q*q;
  const a = junction-10-.04*(.6*q)**2;
  const b = junction-12-.10*(.4*q)**2;
  const pipe = (d,flow) => path(d,ink,2+flow*.26,'stroke-linejoin="round"');
  let svg = pipe('M70 82H202',q)+pipe('M202 82L269 34H339',q*.6)+pipe('M202 82L269 130H339',q*.4);
  svg += '<rect x="15" y="65" width="55" height="34" fill="#fff"/>'+path('M15 53V99H70V53',ink,2)+path('M15 65H70M23 73H62M30 81H55',ink,1.5);
  svg += txt(43,43,'Source') + txt(43,119,'35 m') + txt(135,65,q+' L/s') + dot(202,82,6);
  svg += txt(180,113,'Junction') + txt(180,132,fmt(junction)+' m');
  [a,b].forEach((p,i)=>{
    const y = i ? 130 : 34;
    svg += dot(339,y,6)+txt(298,y-12,fmt(q*(i ? .4 : .6))+' L/s');
    svg += txt(355,y-5,'Outlet '+(i?'B':'A'),'start')+txt(355,y+15,p.toFixed(1)+' m','start',ink);
  });
  render('water',svg,'Minimum pressure head · '+b.toFixed(1)+' m at B',
    'Pressure head at A '+a.toFixed(1)+' m, B '+b.toFixed(1)+' m');
}
function ash() {
  const total = read('depth',' mm')*10;
  const removed = state.ash ? total*.6 : 0;
  const drain = (total-removed)*.25;
  const values = [removed,total-removed-drain,drain];
  let svg = '<defs><pattern id="diagonal" width="5" height="5" patternUnits="userSpaceOnUse"><path d="M0 5L5 0" stroke="black"/></pattern></defs>'+txt(8,20,'Deposit on 1 hectare','start')+txt(429,20,fmt(total)+' m³','end');
  values.forEach((v,i)=>{
    const y = 36+i*43;
    const color = ['url(#diagonal)', '#fff', ink][i];
    svg += txt(8,y+15,['Removed','On surface','Into drains'][i],'start');
    svg += '<rect x="109" y="'+y+'" width="244" height="19" fill="none" stroke="#ccc"/>';
    svg += '<rect x="109" y="'+y+'" width="'+244*v/300+'" height="19" fill="'+color+'" stroke="black"/>';
    svg += txt(430,y+15,fmt(v)+' m³','end');
  });
  render('ash',svg,'Ash entering drains · '+fmt(drain)+' m³',
    'Removed, remaining and washed into drains in cubic metres: '+values.map(fmt).join(', '));
}
function traffic() {
  const q = read('trips');
  const timeA = x => 10*(1+.15*(x/900)**4);
  const timeB = x => 12*(1+.15*(x/750)**4);
  let lo=0,hi=q;
  for(let i=0;i<50;i++){
    const mid=(lo+hi)/2;
    if(timeA(mid)>timeB(q-mid)) hi=mid;
    else lo=mid;
  }
  const a = state.traffic ? 0 : lo, b=q-a;
  let svg='';
  [a,b].forEach((flow,i)=>{
    const y=i?132:32, color=ink, off=!i&&state.traffic;
    const d='M36 82L109 '+y+'H331L404 82';
    svg+=path(d,color,off?1:1.5+flow/280,off?'stroke-dasharray="2 5"':i?'stroke-dasharray="11 4"':'');
    const label=off?'A · Bridge closed':(i?'B':'A')+' · '+fmt(i?q-Math.round(a):Math.round(a))+' veh/h';
    svg+=txt(220,i?158:17,label,'middle',color);
    svg+=txt(220,i?114:59,off?'×':(i?timeB(b):timeA(a)).toFixed(1)+' min','middle',color);
  });
  svg+=dot(36,82,7)+dot(404,82,7)+txt(15,87,'O')+txt(426,87,'D');
  const mean=(a*timeA(a)+b*timeB(b))/q;
  render('traffic',svg,'Mean travel time · '+mean.toFixed(1)+' min',
    'Origin to destination. Route A: '+Math.round(a)+' vehicles, Route B: '+(q-Math.round(a))+' vehicles per hour.');
}
const update={recovery,water,ash,traffic};
document.querySelectorAll('article').forEach(section=>{
  const buttons=section.querySelectorAll('button');
  buttons.forEach(button=>button.addEventListener('click',()=>{
    state[section.id]=Number(button.value);
    buttons.forEach(item=>item.setAttribute('aria-pressed',item===button));
    update[section.id]();
  }));
  section.querySelector('input')?.addEventListener('input',update[section.id]);
  update[section.id]();
});
