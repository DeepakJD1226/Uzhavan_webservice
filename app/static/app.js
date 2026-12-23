"use strict";
const $ = id => document.getElementById(id);
const state = {image:null, preview:null, audioUrl:null, result:null, recording:false, recorder:null, stream:null, timer:null, pending:false, transcribing:false};
const key = () => sessionStorage.getItem("uzhavan-access-key") || "";
const headers = () => key() ? {"X-API-Key":key()} : {};
const el = (tag, text, cls) => {const e=document.createElement(tag); if(text !== undefined)e.textContent=text; if(cls)e.className=cls; return e;};
function error(message){$("error").textContent=message;$("error").hidden=!message;}
async function api(url, options={}) {
  const res = await fetch(url, {...options,headers:{...headers(),...(options.headers||{})}});
  if(!res.ok){let message;try{const body=await res.json();message=typeof body.detail==="string"?body.detail:JSON.stringify(body.detail);}catch{message=`Request failed (${res.status})`;}throw new Error(message);}
  return res;
}
function setPair(target,pair){target.replaceChildren(); for(const language of ["en","ta"]){const p=el("p",pair[language]);p.lang=language;target.append(p);}}
function updateCount(){$("char-count").textContent=`${$("symptoms").value.length} / 2500`;}
$("symptoms").addEventListener("input", updateCount);
function clearResult(){
  state.result=null;
  $("tamil-audio").pause();$("tamil-audio").removeAttribute("src");$("tamil-audio").load();
  if(state.audioUrl)URL.revokeObjectURL(state.audioUrl);
  state.audioUrl=null;$("audio-download").disabled=true;
  $("result").hidden=true;$("empty-state").hidden=false;
}
for(const type of ["input","change"])$("crop-form").addEventListener(type,()=>{
  if(!state.pending&&!state.transcribing)clearResult();
});
$("new-case").addEventListener("click",()=>{
  if(state.pending||state.transcribing||state.recording)return;
  $("crop-form").reset();chooseImage(null);clearResult();updateCount();error("");
  $("voice-status").textContent="New case ready / புதிய ஆய்வு தயார்";
});
function chooseImage(file){
  if(state.pending||state.transcribing||state.recording)return;
  clearResult();error("");
  if(file && (!/^image\/(jpeg|png|webp)$/.test(file.type)||file.size>8*1024*1024)){chooseImage(null);error("Choose a JPG, PNG or WebP under 8 MB / 8 MB-க்கு உட்பட்ட படம் தேவை");return;}
  if(state.preview) URL.revokeObjectURL(state.preview);
  state.preview=null;
  state.image=file;
  $("image-preview").hidden=!file;$("remove-image").hidden=!file;$("upload-prompt").hidden=!!file;
  if(file){state.preview=URL.createObjectURL(file);$("image-preview").src=state.preview;}else{$("image").value="";$("image-preview").removeAttribute("src");}
}
$("image").addEventListener("change",e=>chooseImage(e.target.files[0]));
$("remove-image").addEventListener("click",()=>chooseImage(null));
for(const type of ["dragenter","dragover"]){$("dropzone").addEventListener(type,e=>{e.preventDefault();$("dropzone").classList.add("dragging");});}
for(const type of ["dragleave","drop"]){$("dropzone").addEventListener(type,e=>{e.preventDefault();$("dropzone").classList.remove("dragging");if(type==="drop")chooseImage(e.dataTransfer.files[0]);});}
$("example").addEventListener("click",()=>{if(state.pending||state.transcribing||state.recording)return;chooseImage(null);clearResult();$("crop").value="tomato";$("symptoms").value="தக்காளியின் பழைய இலைகளில் வளையங்களுடன் பழுப்பு புள்ளிகள் உள்ளன. புள்ளிகளைச் சுற்றி மஞ்சள் ஓரம் உள்ளது. என்ன செய்ய வேண்டும்?";updateCount();$("symptoms").focus();});

function buttons(){
  const blocked=state.pending||state.recording||state.transcribing;
  $("new-case").disabled=blocked;$("example").disabled=blocked;
  for(const field of $("crop-form").querySelectorAll("input,select,textarea,button")){
    if(!["record","analyze","audio-input"].includes(field.id))field.disabled=blocked;
  }
  $("analyze").disabled=state.pending||state.recording||state.transcribing;
  $("record").disabled=state.pending||state.transcribing;
  $("audio-input").disabled=state.pending||state.transcribing||state.recording;
}
async function transcribe(file){
  if(!file)return;
  if(file.size>15*1024*1024){error("Audio must be under 15 MB and 120 seconds.");return;}
  clearResult();state.transcribing=true;buttons();error("");$("voice-status").textContent="Transcribing your voice… / உங்கள் குரலை உரையாக்குகிறோம்…";
  try{
    const form=new FormData();form.set("audio",file);form.set("language",$("voice-language").value);
    const data=await(await api("/api/transcribe",{method:"POST",body:form})).json();
    const combined=$("append-voice").checked?[$("symptoms").value.trim(),data.text].filter(Boolean).join("\n"):data.text;
    if(combined.length>2500)throw new Error("The combined transcript is too long. Shorten the typed symptoms first.");
    $("symptoms").value=combined;updateCount();$("symptoms").focus();
    $("voice-status").textContent="Transcript ready. Check names and symptoms before analysing. / உரை தயார். பெயர்களையும் அறிகுறிகளையும் சரிபாருங்கள்.";
  }catch(e){error(e.message);$("voice-status").textContent="Voice could not be transcribed. Try again or type the symptoms. / மீண்டும் முயலுங்கள் அல்லது அறிகுறிகளை எழுதுங்கள்.";}
  finally{state.transcribing=false;$("audio-input").value="";buttons();}
}
$("audio-input").addEventListener("change",e=>transcribe(e.target.files[0]));
function stopRecording(){if(state.recorder && state.recorder.state!=="inactive")state.recorder.stop();}
$("record").addEventListener("click",async()=>{
  if(state.recording){stopRecording();return;}
  if(!navigator.mediaDevices?.getUserMedia || !window.MediaRecorder){error("Microphone access needs localhost or HTTPS. You can upload an audio file instead. / ஒலிக் கோப்பைப் பதிவேற்றலாம்.");return;}
  try{
    clearResult();
    state.stream=await navigator.mediaDevices.getUserMedia({audio:true});
    const type=["audio/webm;codecs=opus","audio/webm","audio/mp4"].find(t=>MediaRecorder.isTypeSupported(t));
    state.recorder=new MediaRecorder(state.stream,type?{mimeType:type}:{});
    const chunks=[];state.recording=true;buttons();$("record").classList.add("recording");$("record").querySelector("span").textContent="Stop recording / நிறுத்துங்கள்";
    const start=Date.now();let limit;
    const timer=setInterval(()=>{$("voice-status").textContent=`Recording ${Math.floor((Date.now()-start)/1000)}s / 120s · பேசுங்கள்`;},1000);
    state.recorder.ondataavailable=e=>{if(e.data.size)chunks.push(e.data);};
    state.recorder.onerror=()=>{error("Recording failed. Please upload an audio file.");stopRecording();};
    state.recorder.onstop=()=>{
      clearInterval(timer);clearTimeout(limit);state.stream.getTracks().forEach(t=>t.stop());state.recording=false;$("record").classList.remove("recording");$("record").querySelector("span").textContent="Record voice / பேசுங்கள்";buttons();
      const mime=state.recorder.mimeType || "audio/webm";const file=new File(chunks,`voice.${mime.includes("mp4")?"m4a":"webm"}`,{type:mime});transcribe(file);
    };
    state.recorder.start();limit=setTimeout(stopRecording,119000);
  }catch(e){state.stream?.getTracks().forEach(t=>t.stop());state.recording=false;buttons();error("Microphone access was not available. Allow access or upload a recording. / ஒலிக் கோப்பைப் பதிவேற்றுங்கள்.");}
});

function setBusy(active){
  state.pending=active;buttons();$("progress").hidden=!active;
  if(active){$("empty-state").hidden=true;$("result").hidden=true;$("tamil-audio").pause();const start=Date.now();state.timer=setInterval(()=>{$("progress-text").textContent=`Working for ${Math.floor((Date.now()-start)/1000)} seconds. Checking evidence and preparing the Tamil narration. / ஆய்வு நடைபெறுகிறது.`;},1000);}
  else{clearInterval(state.timer);$("empty-state").hidden=!!state.result;$("result").hidden=!state.result;}
}
$("crop-form").addEventListener("submit",async e=>{
  e.preventDefault();if(state.pending||state.transcribing||state.recording)return;error("");
  if(!state.image&&!$("symptoms").value.trim()){error("Add a photo or describe the symptoms. / படம் அல்லது அறிகுறிகளை அளிக்கவும்.");return;}
  const form=new FormData(e.target);form.delete("image");if(state.image)form.set("image",state.image);
  form.set("rapid_spread",e.target.elements.rapid_spread.checked?"true":"false");
  clearResult();setBusy(true);
  try{const data=await(await api("/api/analyze",{method:"POST",body:form})).json();state.result=data;await renderResult(data);if(innerWidth<760)$("result").scrollIntoView({behavior:"smooth"});}
  catch(err){clearResult();error(err.message);}
  finally{setBusy(false);}
});
async function renderResult(data){
  const a=data.advice;
  $("result-status").textContent=({
    possible_match:"Possible match · சரிபார்க்கவும்",
    differential:"Check distinguishing signs · அறிகுறிகளை ஒப்பிடுங்கள்",
    no_visible_disease:"No clear disease signs · தெளிவான நோய் அறிகுறி இல்லை",
    out_of_scope:"Crop details needed · பயிர் விவரம் தேவை"
  })[a.status]||"More details needed · கூடுதல் தகவல் தேவை";
  $("diagnosis-en").textContent=a.title.en;$("diagnosis-ta").textContent=a.title.ta;
  for(const k of ["summary","check","urgency","caution"])setPair($(k),a[k]);
  $("alternatives").replaceChildren();
  if(data.alternatives.length){$("alternatives").append(el("p","Candidates to check, not confirmed diagnoses / ஆய்வு செய்ய வேண்டிய சாத்தியங்கள்"));for(const alt of data.alternatives)$("alternatives").append(el("p",`${alt.en} · ${alt.ta}`));}
  $("questions").replaceChildren();for(const q of a.questions){const p=el("p",q.en);const ta=el("span",q.ta);ta.lang="ta";p.append(el("br"),ta);$("questions").append(p);}
  $("plan").replaceChildren();for(const d of a.plan){
    const card=el("article",undefined,"day-card"),num=el("div",undefined,"day-number"),text=el("div",undefined,"day-text");num.append(el("small","Day"),el("span",String(d.day)));
    for(const lang of ["en","ta"]){const block=el("div",undefined,lang);block.lang=lang;block.append(el("h3",d.title[lang]),el("p",d.action[lang]));text.append(block);}
    text.append(el("small",d.basis==="source_adapted"?`Sources / ஆதாரம்: ${d.source_ids.join(", ")}`:"Observation step / கண்காணிப்பு நடவடிக்கை","basis"));card.append(num,text);$("plan").append(card);
  }
  applyLanguage(document.querySelector(".language-tabs .active").dataset.lang);
  $("sources").replaceChildren();if(!data.sources.length)$("sources").append(el("p","No disease-specific evidence was accepted. / குறிப்பிட்ட நோய்க்கான ஆதாரம் ஏற்கப்படவில்லை.","notice"));
  for(const source of data.sources){const a=el("a",`[${source.id}] ${source.title} ↗`,"source");a.href=source.url;a.target="_blank";a.rel="noopener noreferrer";a.append(el("small",`${source.publisher} · Checked ${source.accessed}`));$("sources").append(a);}
  $("warnings").replaceChildren();for(const w of data.warnings){const n=el("div",undefined,"notice");setPair(n,w);$("warnings").append(n);}
  $("trace").textContent=JSON.stringify({basis:data.evidence_basis,decision:data.decision_reason,generation:data.generation_mode,vision:data.vision,retrieval:data.retrieval,timing_seconds:data.timing_seconds,research_status:data.research_status},null,2);
  if(state.audioUrl)URL.revokeObjectURL(state.audioUrl);
  $("tamil-audio").removeAttribute("src");$("audio-download").disabled=true;
  if(data.audio){
    try{const res=await api(`/api/cases/${data.case_id}/${data.audio.filename}`);state.audioUrl=URL.createObjectURL(await res.blob());$("tamil-audio").src=state.audioUrl;$("audio-download").disabled=false;$("audio-description").textContent="Tamil neural voice · முழு அறிக்கை மற்றும் ஏழுநாள் திட்டம்";}
    catch(e){$("audio-description").textContent="Audio could not be loaded. / ஒலியை ஏற்ற முடியவில்லை.";error(e.message);}
  }else{$("tamil-audio").load();$("audio-description").textContent="Audio unavailable / ஒலி கிடைக்கவில்லை";}
}
function applyLanguage(lang){document.querySelectorAll("#plan .en").forEach(e=>e.hidden=lang==="ta");document.querySelectorAll("#plan .ta").forEach(e=>e.hidden=lang==="en");}
document.querySelectorAll(".language-tabs button").forEach(b=>b.addEventListener("click",()=>{document.querySelectorAll(".language-tabs button").forEach(x=>x.classList.toggle("active",x===b));applyLanguage(b.dataset.lang);}));
function download(url,name){const a=el("a");a.href=url;a.download=name;document.body.append(a);a.click();a.remove();}
$("audio-download").addEventListener("click",()=>{if(state.audioUrl)download(state.audioUrl,`Uzhavan_${state.result.case_id.slice(0,8)}_${state.result.audio.filename}`);});
$("download-json").addEventListener("click",async()=>{try{const r=await api(`/api/cases/${state.result.case_id}/report.json`);const u=URL.createObjectURL(await r.blob());download(u,"Uzhavan_crop_report.json");setTimeout(()=>URL.revokeObjectURL(u),1000);}catch(e){error(e.message);}});
$("print").addEventListener("click",()=>window.print());
$("delete-case").addEventListener("click",async()=>{try{await api(`/api/cases/${state.result.case_id}`,{method:"DELETE"});clearResult();}catch(e){error(e.message);}});
$("settings-open").addEventListener("click",()=>{$("access-key").value=key();$("settings-dialog").showModal();});
$("settings-save").addEventListener("click",()=>sessionStorage.setItem("uzhavan-access-key",$("access-key").value));
$("health-check").addEventListener("click",async()=>{sessionStorage.setItem("uzhavan-access-key",$("access-key").value);$("health-status").textContent="Checking…";try{const h=await(await api("/api/health")).json();$("health-status").textContent=`Image: ${h.vision}\nVoice input: ${h.speech}\nRetrieval: ${h.retrieval}\nLLM: ${h.llm}\nTamil neural audio: ${h.tamil_tts}\nPlant classifier: ${h.plant_model}\nModels load on first use. See SETUP.md for first-run downloads.`;}catch(e){$("health-status").textContent=e.message;}});
(async()=>{try{const c=await(await api("/api/catalog")).json();for(const crop of c.crops){const option=el("option",`${crop.name.en} / ${crop.name.ta}`);option.value=crop.id;$("crop").append(option);}$("retention").textContent=c.retention_hours;}catch(e){error("Could not connect to the local server. Refresh after starting the app.");}})();
if("serviceWorker" in navigator){window.addEventListener("load",()=>navigator.serviceWorker.register("/sw.js").catch(()=>{}));}
window.addEventListener("beforeunload",()=>state.stream?.getTracks().forEach(t=>t.stop()));
