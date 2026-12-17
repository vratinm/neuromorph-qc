(function(){
  const $=(s,r=document)=>r.querySelector(s), $$=(s,r=document)=>[...r.querySelectorAll(s)];
  // reading level, remembered on this device
  let lvl='patient'; try{lvl=localStorage.getItem('urneuro-level')||'patient'}catch(e){}
  const setLevel=l=>{document.body.dataset.level=l;$$('[data-set-level]').forEach(b=>{
    const active=b.dataset.setLevel===l;
    b.classList.toggle('on',active);
    b.setAttribute('aria-pressed',String(active));
  });
    try{localStorage.setItem('urneuro-level',l)}catch(e){}};
  setLevel(lvl); $$('[data-set-level]').forEach(b=>b.addEventListener('click',()=>setLevel(b.dataset.setLevel)));
  const menu=$('.mobile-menu');
  document.addEventListener('click',e=>{if(menu.open && !menu.contains(e.target)) menu.open=false});
  document.addEventListener('keydown',e=>{
    if(menu.open && e.key==='Escape'){menu.open=false; $('summary',menu).focus()}
  });
  const questions=$$('.home-questions button');
  questions.forEach(btn=>btn.addEventListener('click',()=>{
    questions.forEach(other=>{
      other.setAttribute('aria-pressed',String(btn===other));
      document.getElementById(other.getAttribute('aria-controls')).hidden=btn!==other;
    });
  }));
  // 3D and chart loading
  const cfg={displaylogo:false,responsive:true};
  async function loadPlot(el){
    if(el.dataset.loaded||!window.Plotly) return; el.dataset.loaded='1'; el.innerHTML='<span class="muted">Drawing the brain…</span>';
    try{const f=await (await fetch(el.dataset.fig)).json(); el.classList.add('drawn');
      el.innerHTML='<div class="plotbox"></div>'; const box=el.firstChild;
      await Plotly.newPlot(box,f.data,Object.assign(f.layout||{},{autosize:true,width:box.clientWidth}),cfg);
      if(f.frames&&f.frames.length) Plotly.addFrames(box,f.frames);}
    catch(e){el.innerHTML='<span class="muted">Could not load this view.</span>';}
  }
  const io=new IntersectionObserver(es=>es.forEach(e=>{if(e.isIntersecting&&e.target.offsetParent) loadPlot(e.target)}),{rootMargin:'200px'});
  const watch=()=>$$('.plot,.plot-static').forEach(el=>{if(!el.dataset.loaded) io.observe(el)});
  $$('.plot .load').forEach(b=>b.addEventListener('click',()=>loadPlot(b.parentElement)));
  // tabs (one set per page) and stage switches
  // The mobile picker uses the same groups, deep links and active topic as the desktop directory.
  const directory=$('.anat-nav');
  const picker=document.createElement('select');
  if(directory){
    picker.className='topic-picker';
    picker.setAttribute('aria-label','Choose a topic');
    for(const group of $$('.anat-group',directory)){
      const options=document.createElement('optgroup');
      options.label=$('.mm-head',group).textContent;
      for(const item of $$('[data-tab]',group)) options.append(new Option(item.textContent,item.dataset.tab));
      picker.append(options);
    }
    directory.before(picker);
    picker.addEventListener('change',()=>{showTab(picker.value); history.replaceState(null,'','#'+picker.value)});
  }
  const showTab=id=>{const btns=$$('[data-tab]'); if(!btns.some(b=>b.dataset.tab===id)) return false;
    if(directory) picker.value=id;
    btns.forEach(b=>b.classList.toggle('on',b.dataset.tab===id)); $$('[data-pane]').forEach(p=>p.hidden=p.dataset.pane!==id);
    setTimeout(()=>{watch(); $$('[data-pane="'+id+'"] .plotbox, [data-pane="'+id+'"] #parchart, [data-pane="'+id+'"] #trajchart')
      .forEach(el=>{if(window.Plotly&&el._fullLayout) Plotly.Plots.resize(el)})},30); return true;};
  $$('[data-tab]').forEach(b=>b.addEventListener('click',()=>{showTab(b.dataset.tab); history.replaceState(null,'','#'+b.dataset.tab)}));
  $$('[data-tab-go]').forEach(b=>b.addEventListener('click',()=>{showTab(b.dataset.tabGo); history.replaceState(null,'','#'+b.dataset.tabGo); window.scrollTo({top:0,behavior:'smooth'})}));
  const first=$('[data-tab]'); if(first){ if(!(location.hash&&showTab(location.hash.slice(1)))) showTab(first.dataset.tab); }
  $$('[data-show-stage]').forEach(b=>b.addEventListener('click',()=>{const box=b.closest('.seg').parentElement;
    $$('.seg button',box).forEach(x=>x.classList.toggle('on',x===b));
    $$(':scope > .stage',box).forEach(s=>s.hidden=s.dataset.stage!==b.dataset.showStage); setTimeout(watch,30);}));
  $$('.seg').forEach(s=>{if(!$('.on',s)){const b=$('button',s); if(b) b.classList.add('on')}});
  // evidence filter
  const f=$('.filter'); if(f) f.addEventListener('input',()=>{const q=f.value.toLowerCase();
    $$('table.evidence tr').forEach((r,i)=>{if(i) r.hidden=!r.textContent.toLowerCase().includes(q)})});
  // lifestyle: two profiles, population bars, illustrative curves
  const par=$('#parchart'), traj=$('#trajchart');
  function profiles(){const p={A:{},B:{}}; $$('select[data-profile]').forEach(s=>p[s.dataset.profile][s.dataset.factor]=s.value==='not'); return p;}
  function draw(){ if(!window.Plotly) return setTimeout(draw,200); const p=profiles();
    $$('[data-trigger]').forEach(b=>{const who=['A','B'].filter(k=>p[k][b.dataset.trigger]); $('.flag',b).textContent=who.length?'not managed in Profile '+who.join(' and '):''});
    if(par){const d=JSON.parse(par.dataset.par).sort((a,b)=>a.par-b.par);
      const col=d.map(x=>(p.A[x.id]||p.B[x.id])?'#c8873a':'#9a958a');
      Plotly.react(par,[{type:'bar',orientation:'h',x:d.map(x=>x.par),y:d.map(x=>x.name),marker:{color:col},text:d.map(x=>x.par.toFixed(1)+'%'),
        textposition:'outside',hovertemplate:'%{y}: %{x:.1f}%<extra></extra>'}],
        {height:60+34*d.length,margin:{l:10,r:10,t:20,b:40},xaxis:{title:'Population attributable risk for stroke (%), INTERSTROKE',range:[0,60]},
         yaxis:{automargin:true},paper_bgcolor:'rgba(0,0,0,0)',plot_bgcolor:'rgba(0,0,0,0)',font:{family:'Montserrat'}},cfg);}
    if(traj){const n=+traj.dataset.n, xs=[...Array(60).keys()].map(i=>i/59), tr=[], cols={A:'#3f3d9e',B:'#c8873a'}, rgb={A:'63,61,158',B:'200,135,58'};
      ['A','B'].forEach(k=>{const u=Object.values(p[k]).filter(Boolean).length, st=0.25+0.5*(u/Math.max(n,1));
        const y=xs.map(x=>1-st*Math.pow(x,1.6)), b=xs.map(x=>0.08+0.12*x);
        tr.push({x:xs.concat([...xs].reverse()),y:y.map((v,i)=>v+b[i]).concat(y.map((v,i)=>v-b[i]).reverse()),fill:'toself',
          fillcolor:'rgba('+rgb[k]+',.14)',line:{width:0},hoverinfo:'skip',type:'scatter',showlegend:false});
        tr.push({x:xs,y:y,mode:'lines',line:{color:cols[k],width:3},name:'Profile '+k,type:'scatter',
          hovertemplate:'Profile '+k+': '+u+' factor(s) not managed<extra></extra>'});});
      Plotly.react(traj,tr,{height:380,showlegend:true,margin:{l:40,r:10,t:20,b:40},paper_bgcolor:'rgba(0,0,0,0)',plot_bgcolor:'rgba(0,0,0,0)',
        xaxis:{title:'Time (years; no scale)',showticklabels:false},yaxis:{title:'Brain and vascular health (concept; no units)',showticklabels:false,range:[0,1.15]},
        font:{family:'Montserrat'}},cfg);}
  }
  if(par||traj){$$('select[data-profile]').forEach(s=>s.addEventListener('change',draw)); window.addEventListener('load',draw);}
  window.addEventListener('load',watch);
})();
