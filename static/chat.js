(function(){
  const messagesEl = document.getElementById('messages');
  const inputEl = document.getElementById('messageInput');
  const sendBtn = document.getElementById('sendBtn');
  const resetBtn = document.getElementById('resetBtn');
  const newConvBtn = document.getElementById('newConvBtn');
  const serverUrlInput = document.getElementById('serverUrl');
  const systemPromptInput = document.getElementById('systemPrompt');

  // use localStorage for conversation id
  function genId(){return 'conv-'+Math.random().toString(36).slice(2,10)}
  let conversationId = localStorage.getItem('blm_conversation_id') || genId();
  localStorage.setItem('blm_conversation_id', conversationId);

  function appendMessage(role, text){
    const el = document.createElement('div');
    el.className = 'msg ' + (role==='user'? 'user':'assistant');
    const bubble = document.createElement('div');
    bubble.className = 'bubble';
    bubble.textContent = text;
    el.appendChild(bubble);
    messagesEl.appendChild(el);
    messagesEl.scrollTop = messagesEl.scrollHeight;
  }

  async function sendMessage(){
    const text = inputEl.value.trim();
    if(!text) return;
    appendMessage('user', text);
    inputEl.value = '';

    const payload = {
      message: text,
      conversation_id: conversationId,
      system_prompt: systemPromptInput.value || ''
    };

    const base = serverUrlInput.value.replace(/\/$/, '');
    try{
      sendBtn.disabled = true;
      const res = await fetch(base + '/chat', {
        method: 'POST',
        headers:{'Content-Type':'application/json'},
        body: JSON.stringify(payload)
      });
      if(!res.ok){
        const err = await res.json().catch(()=>({error:res.statusText}));
        appendMessage('assistant', 'Error: '+(err.error||res.statusText));
        return;
      }
      const data = await res.json();
      appendMessage('assistant', data.assistant_response || '(no response)');
    }catch(e){
      appendMessage('assistant', 'Network error: '+e.message);
    }finally{sendBtn.disabled=false}
  }

  sendBtn.addEventListener('click', sendMessage);
  inputEl.addEventListener('keydown', (e)=>{if(e.key==='Enter') sendMessage();});

  resetBtn.addEventListener('click', async ()=>{
    const base = serverUrlInput.value.replace(/\/$/, '');
    try{
      await fetch(base + '/reset', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({conversation_id:conversationId, system_prompt: systemPromptInput.value||''})});
      messagesEl.innerHTML='';
      appendMessage('assistant', 'Conversation reset.');
    }catch(e){
      appendMessage('assistant', 'Reset failed: '+e.message);
    }
  });

  newConvBtn.addEventListener('click', ()=>{
    conversationId = genId();
    localStorage.setItem('blm_conversation_id', conversationId);
    messagesEl.innerHTML='';
    appendMessage('assistant', 'Started new conversation: '+conversationId);
  });

  // show initial assistant message
  appendMessage('assistant', 'Ready — server: ' + serverUrlInput.value + ' (conversation ' + conversationId + ')');
})();
