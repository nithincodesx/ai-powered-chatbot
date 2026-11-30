let sessionId=null;const chat=document.getElementById('chat');
function add(who,text){const d=document.createElement('div');d.className=who;d.textContent=text;chat.appendChild(d);chat.scrollTop=chat.scrollHeight;}
add('bot','Hello! How can I help you today?');
document.getElementById('form').addEventListener('submit',async e=>{e.preventDefault();const inp=document.getElementById('input');const msg=inp.value.trim();if(!msg)return;add('user',msg);inp.value='';const r=await fetch('/chat',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({message:msg,session_id:sessionId})});const j=await r.json();sessionId=j.session_id;add('bot',j.response+`  [${j.intent} · ${j.confidence}]`);});
