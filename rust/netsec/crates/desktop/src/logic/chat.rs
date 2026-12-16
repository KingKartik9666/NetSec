//! Port of `chatStream.ts` (pending-sentence merge, badges, footer, reply meta, the XAI gate, event parsing),
//! `RevealText.tsx`'s pace and the stale-reply rule of `chatNavigation.ts`, plus the pure pieces of `Chat.tsx`
//! (transcript items, the fresh answer's index, the composer limit). Tests: `web/tests/chat-stream.test.mjs`.
use serde_json::Value;
use std::time::Duration;

pub const UNAVAILABLE_LABEL:&str="Template (model unavailable)";
pub const FAILED_LABEL:&str="Template (model output failed verification)";
pub const NETSEC_LABEL:&str="NetSec text";
/// Owner, 3 Nov 2026: the explainer only explains a selected XAI result. Without one it never starts; this is the text shown instead.
pub const CHOOSE_XAI:&str="Choose an XAI method and generate its explanation first; the plain-English explainer only explains a selected XAI result.";
/// A deadline, server error or empty output means the model could not answer; any other first failure is a verifier rule.
const UNAVAILABLE:[&str;3]=["deadline","generation_error","empty_output"];

/// What a turn's watcher shows when the answer stops making progress (`Chat.tsx` `watch`).
pub const TIMEOUT:&str="The local answer did not finish in time. Clear the chat and ask again.";
/// `useOpenChat`: the create call answered without an id.
pub const NO_CONTEXT:&str="No verified chat context was returned.";
/// `Chat.tsx` `start`: the send answered for another context.
pub const WRONG_CONTEXT:&str="The reply belongs to a different context.";
/// The composer's `maxLength`.
pub const MAX_QUESTION:usize=300;
/// A running turn's view is fetched this long after the previous view arrived.
pub const POLL:Duration=Duration::from_millis(300);
/// A running turn that shows no progress for this long stops being watched, with `TIMEOUT`.
pub const STALL:Duration=Duration::from_secs(90);
/// Follow-ups follow the selected XAI method's preset (owner redesign, 3 Nov 2026); the explainer gives no advice, so none is suggested.
pub const SUGGESTIONS:[&str;4]=["Explain it more simply","Summarize the scores","More detail","What does this XAI show?"];

/// JavaScript truthiness of a JSON value (`null`, `false`, `0`, `""` and a missing field are false).
fn truthy(value:&Value)->bool{
    match value{Value::Null=>false,Value::Bool(b)=>*b,Value::Number(n)=>n.as_f64().is_some_and(|v|v!=0.0&&!v.is_nan()),Value::String(s)=>!s.is_empty(),_=>true}
}
fn revision(view:&Value)->u64{view["revision"].as_u64().unwrap_or(0)}

/// The source label of one verified sentence.
pub fn badge(sentence:&Value)->&'static str{
    match sentence["source"].as_str(){
        Some("netsec")=>NETSEC_LABEL,
        Some("template")=>match sentence["violation"].as_str().filter(|v|!v.is_empty()){
            None=>"Template",
            Some(violation)=>if UNAVAILABLE.contains(&violation.split(':').next().unwrap_or("")){UNAVAILABLE_LABEL}else{FAILED_LABEL},
        },
        _=>"Model",
    }
}
/// A sentence's label: the badge it was given when it arrived, else its own.
pub fn label_of(sentence:&Value)->&str{sentence["badge"].as_str().filter(|b|!b.is_empty()).unwrap_or_else(||badge(sentence))}
/// The label a screen reader hears before a run of sentences from one source (`Chat.tsx` `shortLabel`).
pub fn short_label(label:&str)->&str{
    match label{UNAVAILABLE_LABEL=>"NetSec template, model unavailable",FAILED_LABEL=>"NetSec template, a model sentence failed the evidence check",other=>other}
}
/// The answer's text as assistive technology receives it: each run of sentences from one source starts with its label.
pub fn spoken(sentences:&[Value])->String{
    let mut out=String::new();let mut last="";
    for sentence in sentences{
        let label=label_of(sentence);
        if out.is_empty()||label!=last{out.push_str(short_label(label));out.push_str(": ");}
        out.push_str(sentence["text"].as_str().unwrap_or(""));out.push(' ');last=label;
    }
    out.trim_end().to_owned()
}

/// The answer and, apart from it, the fixed NetSec footer (shown once, after the answer).
pub fn split_footer(sentences:&[Value])->(Vec<Value>,Vec<Value>){
    sentences.iter().cloned().partition(|sentence|sentence["part"]!="footer")
}

/// The text shown instead of the explainer when the context has no selected XAI method; empty when it has one.
pub fn xai_required(context:Option<&Value>)->String{
    let Some(context)=context else{return String::new()};
    if truthy(&context["xai_method"]){return String::new();}
    context["xai_required"].as_str().filter(|s|!s.is_empty()).unwrap_or(CHOOSE_XAI).to_owned()
}

/// Every server view goes through here, so a late or out-of-order view never removes a sentence already shown.
/// `context` is `None` for the first view of a context.
pub fn merge_pending(context:Option<&Value>,fresh:Value)->Value{
    // Views of an older revision, and busy views of a turn that has already finished, arrive late: ignore them.
    if let Some(context)=context{
        let (old,new)=(revision(context),revision(&fresh));
        if new<old||(new==old&&!truthy(&context["busy"])&&truthy(&fresh["busy"])){return context.clone();}
    }
    let mut fresh=fresh;
    if !fresh.is_object(){return fresh;}
    if !truthy(&fresh["pending"]){fresh["pending"]=Value::Null;return fresh;}
    let shown=match context{Some(context) if revision(context)==revision(&fresh)=>context["pending"]["sentences"].as_array().cloned().unwrap_or_default(),_=>Vec::new()};
    let incoming=fresh["pending"]["sentences"].as_array().cloned().unwrap_or_default();
    let sentences=if incoming.len()<=shown.len(){shown}else{
        let mut all=shown;let from=all.len();
        all.extend(incoming.into_iter().skip(from).map(|mut sentence|{let label=badge(&sentence);if sentence.is_object(){sentence["badge"]=Value::from(label);}sentence}));
        all
    };
    if fresh["pending"].is_object(){fresh["pending"]["sentences"]=Value::Array(sentences);}
    fresh
}

/// Where a reveal continues when its text changes: from the current position while the new text extends the old one,
/// otherwise from the start. Positions count characters (code points).
pub fn reveal_from(previous:&str,next:&str,shown:usize)->usize{
    if next.starts_with(previous){shown.min(previous.chars().count())}else{0}
}

/// Complete `view` events in `buffer`, and the unfinished tail to keep for the next chunk. A trailing `\r` stays in the
/// tail, because its `\n` may arrive in the next chunk. (The native panel polls `chat_view`; this keeps the stream format's
/// rules and their test for the loopback HTTP transport's event stream.)
#[allow(dead_code)]
pub fn parse_events(buffer:&str)->(Vec<Value>,String){
    let mut text=String::with_capacity(buffer.len());let mut chars=buffer.chars().peekable();
    while let Some(c)=chars.next(){
        if c=='\r'{match chars.peek(){Some('\n')=>{chars.next();text.push('\n');}Some(_)=>text.push('\n'),None=>text.push('\r')}}else{text.push(c);}
    }
    let mut blocks:Vec<&str>=text.split("\n\n").collect();
    let rest=blocks.pop().unwrap_or("").to_owned();let mut views=Vec::new();
    for block in blocks{
        let (mut event,mut data)=("message",Vec::new());
        for line in block.split('\n'){
            if let Some(value)=line.strip_prefix("event:"){event=value.trim();}
            else if let Some(value)=line.strip_prefix("data:"){data.push(value.strip_prefix(' ').unwrap_or(value));}
        }
        if event=="view"&&!data.is_empty(){if let Ok(view)=serde_json::from_str(&data.join("\n")){views.push(view);}}
    }
    (views,rest)
}

/// `Number.prototype.toFixed(1)`: like Rust's formatting except that an exact tie rounds away from zero (`0.25` gives `0.3`).
pub fn fixed1(value:f64)->String{
    let quarters=value*4.0;
    let tie=quarters.fract()==0.0&&(quarters as i64)%2!=0;
    format!("{:.1}",if tie{value+0.05*value.signum()}else{value})
}

/// The line under a finished answer: model, device (CPU is slower), elapsed seconds and the verifier result, joined by
/// `separator` (React joins with a middle dot; the native panel uses commas).
pub fn reply_meta(reply:&Value,separator:&str)->String{
    if reply["status"]!="completed"{return String::new();}
    let grounding=&reply["grounding"];let executed=reply["llm_executed"]==true;
    let device=match reply["device"].as_str(){Some("gpu")=>"GPU",Some("cpu")=>"CPU (slower)",_ if truthy(&reply["device"])=>"device unknown",_=>""};
    let check=if grounding["passed"]==true{"every sentence passed the checks"}
        else if grounding["template_label"]==UNAVAILABLE_LABEL{if executed{"the model stopped early; NetSec template text follows"}else{"model unavailable; NetSec template text"}}
        else if executed{"a sentence failed the checks; NetSec template text follows"}else{"the model text failed the checks; NetSec template text"};
    let seconds=grounding["seconds"].as_f64().map(|s|format!("{} s",fixed1(s))).unwrap_or_default();
    [reply["model"].as_str().unwrap_or(""),device,seconds.as_str(),check].into_iter().filter(|part|!part.is_empty()).collect::<Vec<_>>().join(separator)
}

/// One transcript entry: a finished message, or the running turn's question and (once a sentence is verified) its answer.
#[derive(Clone,Debug,PartialEq)]
pub struct Item{pub user:bool,pub text:String,pub sentences:Option<Vec<Value>>,pub reply:Option<Value>}
impl Item{
    /// "You", the scope policy, or the assistant.
    pub fn role(&self)->&'static str{
        if self.user{"You"}else if self.reply.as_ref().is_some_and(|r|r["status"]=="out_of_scope"){"NetSec scope policy"}else{"Local XAI assistant"}
    }
    /// The verified sentences: the running turn's, else the reply's.
    pub fn all_sentences(&self)->Vec<Value>{
        self.sentences.clone().or_else(||self.reply.as_ref().and_then(|r|r["sentences"].as_array().cloned())).unwrap_or_default()
    }
}
/// The running turn shows as its question and, once a sentence is verified, an answer at the index its finished reply takes.
pub fn items(context:&Value)->Vec<Item>{
    let mut items:Vec<Item>=context["messages"].as_array().into_iter().flatten().map(|m|Item{user:m["role"]=="user",text:m["text"].as_str().unwrap_or("").to_owned(),
        sentences:None,reply:m["reply"].is_object().then(||m["reply"].clone())}).collect();
    let pending=&context["pending"];
    if pending.is_object(){
        items.push(Item{user:true,text:pending["question"].as_str().unwrap_or("").to_owned(),sentences:None,reply:None});
        let sentences=pending["sentences"].as_array().cloned().unwrap_or_default();
        if !sentences.is_empty(){items.push(Item{user:false,text:String::new(),sentences:Some(sentences),reply:None});}
    }
    items
}
/// The index of the answer a send produced: an accepted (busy) turn's answer comes after its question; a gated question's
/// policy reply is the last message.
pub fn fresh_after_send(turn:&Value)->Option<usize>{
    let count=turn["messages"].as_array().map_or(0,Vec::len);
    if truthy(&turn["busy"]){Some(count+1)}else{count.checked_sub(1)}
}
/// What a watcher counts as progress: a new revision, message or verified sentence.
pub fn progress(view:&Value)->(u64,usize,usize){
    (revision(view),view["messages"].as_array().map_or(0,Vec::len),view["pending"]["sentences"].as_array().map_or(0,Vec::len))
}

/// Follows a running turn. React follows it over server-sent events, which keep it alive for as long as sentences
/// come, and gives its polling fallback 90 s; the native panel only polls, so the 90 s count from the last progress.
/// Times are seconds on one clock (the frame time).
#[derive(Debug,Clone,PartialEq)]
pub struct Watch{last:(u64,usize,usize),since:f64}
impl Watch{
    pub fn new(view:&Value,now:f64)->Self{Self{last:progress(view),since:now}}
    /// Records a view; true (and the stall timer restarts) when it shows progress.
    pub fn observe(&mut self,view:&Value,now:f64)->bool{
        let seen=progress(view);
        if seen==self.last{return false;}
        self.last=seen;self.since=now;true
    }
    /// No progress for `STALL`: stop watching and show `TIMEOUT`.
    pub fn stalled(&self,now:f64)->bool{now-self.since>STALL.as_secs_f64()}
}

/// What an opened chat does once its context has loaded (`Chat.tsx`, the mount effect).
#[derive(Clone,Copy,Debug,PartialEq,Eq)]
pub enum Next{
    /// A turn is already running (the chat was reopened mid-answer): follow it.
    Watch,
    /// "Explain in plain English" opened a discussion without messages and with a selected XAI result: ask for it.
    Explain,
    /// Show the discussion as it is.
    Idle,
}
pub fn after_load(view:&Value,initial:bool)->Next{
    if truthy(&view["busy"]){Next::Watch}
    else if initial&&view["messages"].as_array().is_none_or(Vec::is_empty)&&xai_required(Some(view)).is_empty(){Next::Explain}
    else{Next::Idle}
}

/// The line under the chat's title.
pub fn heading(context:Option<&Value>,loading:bool)->String{
    match context{
        Some(context)=>{
            let method=context["method"].as_str().filter(|m|!m.is_empty()).map_or_else(||"no XAI method chosen".to_owned(),str::to_uppercase);
            let source=if context["source"]=="live"{"pinned live window"}else{"pinned analysis observation"};
            format!("{}, {method}, {source}",context["model_label"].as_str().unwrap_or(""))
        }
        None if loading=>"Loading pinned evidence\u{2026}".into(),
        None=>"Pinned evidence unavailable".into(),
    }
}
/// The wait notice while a turn runs.
pub fn wait_text(context:Option<&Value>)->&'static str{
    if context.is_some_and(|c|c["pending"]["sentences"].as_array().is_some_and(|s|!s.is_empty())){"Checking each sentence before it is shown\u{2026}"}else{"Working locally with this evidence\u{2026}"}
}

/// The question to send: trimmed, nonempty and within the composer limit.
pub fn sendable(question:&str)->Option<String>{
    let text=question.trim();(!text.is_empty()&&text.chars().count()<=MAX_QUESTION).then(||text.to_owned())
}
/// Keeps the composer within its limit (characters, as the server counts them).
pub fn clamp_question(question:&mut String){
    if let Some((at,_))=question.char_indices().nth(MAX_QUESTION){question.truncate(at);}
}

/// The stale-reply rule of `chatNavigation.ts` and `Chat.tsx`: every request takes a ticket; a newer request, a changed
/// source or a close takes a new one, and replies carrying an older ticket are dropped.
#[derive(Default,Debug)]
pub struct Generation(u64);
impl Generation{
    pub fn next(&mut self)->u64{self.0+=1;self.0}
    pub fn current(&self,ticket:u64)->bool{ticket==self.0}
}

/// `RevealText`'s pace in characters per second: a steady reading speed; long texts speed up so none takes much more than seven seconds.
pub fn reveal_rate(total:usize)->f64{(total as f64/7.0).max(55.0)}
/// How long one released character takes to fade in (`.reveal-char`, 0.6 s).
pub const FADE:f64=0.6;

/// The progressive release of one fresh answer (`Spoken` with its `RevealText`s): the first sentence starts at once,
/// each next one once the previous is fully shown, and each is revealed character by character (code points) at
/// `reveal_rate`. A sentence whose text grows keeps revealing from where it is; any other change restarts it.
#[derive(Default,Debug)]
pub struct Reveal{parts:Vec<Part>,released:usize,finished:bool}
#[derive(Debug,Clone)]
struct Part{text:String,total:usize,from:usize,start:f64,rate:f64,shown:usize}
impl Part{
    fn new(text:&str,from:usize,start:f64)->Self{let total=text.chars().count();Self{text:text.to_owned(),total,from:from.min(total),start,rate:reveal_rate(total),shown:from.min(total)}}
    fn at(&self,now:f64)->usize{(self.from+((now-self.start).max(0.0)*self.rate).floor() as usize).min(self.total)}
}
impl Reveal{
    /// Advances to `now` (seconds) for this frame's sentence texts; returns how many characters of each are shown
    /// (0 for a sentence that waits for the one before it).
    pub fn step(&mut self,texts:&[&str],now:f64)->Vec<usize>{
        self.released=self.released.max(1);self.parts.truncate(texts.len());
        let mut shown=Vec::with_capacity(texts.len());
        for (index,text) in texts.iter().enumerate(){
            if index>=self.released{shown.push(0);continue;}
            match self.parts.get_mut(index){
                Some(part) if part.text==*text=>{}
                Some(part)=>{let from=reveal_from(&part.text,text,part.shown);*part=Part::new(text,from,now);}
                None=>self.parts.push(Part::new(text,0,now)),
            }
            let part=&mut self.parts[index];part.shown=part.at(now);
            if part.shown>=part.total{self.released=self.released.max(index+2);}
            shown.push(part.shown);
        }
        self.finished=shown.iter().zip(&self.parts).all(|(n,p)|*n>=p.total)&&shown.len()==self.parts.len();
        shown
    }
    /// Every sentence of the last step is fully shown (the panel waits for `settled`).
    #[cfg(test)]
    pub fn finished(&self)->bool{self.finished}
    /// Finished, and the last released characters have faded in: the answer can be drawn as plain text.
    pub fn settled(&self,now:f64)->bool{
        self.finished&&self.parts.iter().enumerate().all(|(index,part)|part.total<=part.from||self.alpha(index,part.total-1,now)>=1.0)
    }
    /// The characters of sentence `index` that are still fading in at `now`: `(first, shown)`; earlier ones are settled.
    pub fn fading(&self,index:usize,now:f64)->(usize,usize){
        let Some(part)=self.parts.get(index) else{return (0,0)};
        let shown=part.at(now);let window=(part.rate*FADE).ceil() as usize+4;
        (shown.saturating_sub(window).max(part.from),shown)
    }
    /// The opacity of character `char_index` of sentence `index` at `now` (fades in over `FADE` from when it is released).
    pub fn alpha(&self,index:usize,char_index:usize,now:f64)->f32{
        let Some(part)=self.parts.get(index) else{return 1.0};
        if char_index<part.from{return 1.0;}
        let released=part.start+(char_index-part.from+1) as f64/part.rate;
        ((now-released)/FADE).clamp(0.0,1.0) as f32
    }
}

#[cfg(test)]mod tests{
    //! `web/tests/chat-stream.test.mjs`, same inputs and expected outputs.
    use super::*;
    use serde_json::json;

    fn sentence(text:&str)->Value{sentence_from(text,"model",None)}
    fn sentence_from(text:&str,source:&str,violation:Option<&str>)->Value{json!({"text":text,"source":source,"violation":violation})}
    fn view(revision:u64,sentences:Vec<Value>)->Value{json!({"id":"c1","revision":revision,"busy":true,"messages":[],"pending":{"question":"Why?","sentences":sentences}})}
    fn texts(context:&Value)->Vec<String>{context["pending"]["sentences"].as_array().unwrap().iter().map(|s|s["text"].as_str().unwrap().to_owned()).collect()}
    fn badges(context:&Value)->Vec<String>{context["pending"]["sentences"].as_array().unwrap().iter().map(|s|s["badge"].as_str().unwrap().to_owned()).collect()}

    #[test]fn pending_sentences_are_appended_in_order_and_never_lost_to_a_stale_view(){
        let mut context=merge_pending(Some(&view(1,vec![])),view(1,vec![sentence("One.")]));
        context=merge_pending(Some(&context),view(1,vec![sentence("One."),sentence("Two.")]));
        assert_eq!(texts(&context),["One.","Two."]);
        let first=context["pending"]["sentences"][0].clone();
        // A late poll or event with fewer sentences of the same turn keeps what is already shown.
        context=merge_pending(Some(&context),view(1,vec![sentence("One.")]));
        assert_eq!(texts(&context),["One.","Two."]);
        context=merge_pending(Some(&context),view(1,vec![sentence("One."),sentence("Two."),sentence("Three.")]));
        assert_eq!(texts(&context),["One.","Two.","Three."]);
        assert_eq!(context["pending"]["sentences"][0],first,"already released sentences keep their identity");
    }

    #[test]fn the_first_view_of_a_context_is_taken_whole_with_badges(){
        let first=merge_pending(None,view(4,vec![sentence("One."),sentence_from("Fixed.","template",Some("number: 7"))]));
        assert_eq!(first["revision"],4);
        assert_eq!(badges(&first),["Model","Template (model output failed verification)"]);
        let empty=merge_pending(None,json!({"id":"c1","revision":0,"busy":false,"messages":[]}));
        assert!(empty.as_object().unwrap().contains_key("pending"));assert_eq!(empty["pending"],Value::Null);
    }

    #[test]fn a_revision_change_drops_the_pending_sentences(){
        let streaming=merge_pending(Some(&view(1,vec![])),view(1,vec![sentence("One."),sentence("Two.")]));
        let cleared=merge_pending(Some(&streaming),json!({"id":"c1","revision":2,"busy":false,"messages":[],"pending":null}));
        assert_eq!(cleared["pending"],Value::Null);
        assert_eq!(cleared["revision"],2);
        let next=merge_pending(Some(&streaming),view(3,vec![sentence("New.")]));
        assert_eq!(texts(&next),["New."]);
        // An older revision arriving late is ignored.
        assert_eq!(merge_pending(Some(&cleared),view(1,vec![sentence("Late.")])),cleared);
    }

    #[test]fn a_finished_turn_replaces_the_pending_view_and_a_stale_busy_view_cannot_resurrect_it(){
        let streaming=merge_pending(Some(&view(1,vec![])),view(1,vec![sentence("One.")]));
        let done=merge_pending(Some(&streaming),json!({"id":"c1","revision":1,"busy":false,"pending":null,
            "messages":[{"role":"user","text":"Why?"},{"role":"assistant","text":"One.","reply":{"status":"completed","sentences":[sentence("One.")]}}]}));
        assert_eq!(done["busy"],false);
        assert_eq!(done["pending"],Value::Null);
        assert_eq!(done["messages"].as_array().unwrap().len(),2);
        assert_eq!(merge_pending(Some(&done),view(1,vec![sentence("One.")])),done);
    }

    #[test]fn a_template_badge_is_set_when_source_is_template(){
        let merged=merge_pending(Some(&view(1,vec![])),view(1,vec![sentence("One."),sentence_from("Fixed text.","template",Some("number: 99 is not in the evidence")),
            sentence_from("Fixed text.","template",Some("deadline: answer deadline"))]));
        assert_eq!(badges(&merged),["Model","Template (model output failed verification)","Template (model unavailable)"]);
        assert_eq!(badge(&sentence_from("x","template",Some("generation_error: server stopped"))),"Template (model unavailable)");
        assert_eq!(badge(&sentence_from("x","template",Some("empty_output: the model wrote no sentence"))),"Template (model unavailable)");
        assert_eq!(badge(&sentence_from("x","template",Some("feature: unknown name"))),"Template (model output failed verification)");
        assert_eq!(badge(&sentence("x")),"Model");
    }

    #[test]fn a_growing_text_keeps_revealing_from_the_current_position_and_restarts_when_its_prefix_changes(){
        assert_eq!(reveal_from("","One.",0),0);
        assert_eq!(reveal_from("One.","One. Two.",4),4);
        assert_eq!(reveal_from("One.","One. Two.",2),2);
        assert_eq!(reveal_from("One.","Two.",4),0);
        assert_eq!(reveal_from("One. Two.","One.",9),0);
        // Positions count characters, not UTF-16 units.
        assert_eq!(reveal_from("Où","Où 😀 ok",2),2);
        assert_eq!(reveal_from("😀😀","😀😀 ok",5),2);
    }

    #[test]fn server_sent_view_events_are_parsed_across_chunk_boundaries(){
        let (first,second)=(json!({"id":"c1","revision":1,"busy":true}),json!({"id":"c1","revision":1,"busy":false}));
        let wire=format!(": keep-alive\n\nevent: view\ndata: {first}\n\nevent: view\r\ndata: {second}\r\n\r\n");
        assert_eq!(parse_events(&wire),(vec![first.clone(),second.clone()],String::new()));
        let cut=wire.len()-7;
        let (views,rest)=parse_events(&wire[..cut]);
        assert_eq!(views,[first.clone()]);
        assert_eq!(parse_events(&format!("{rest}{}",&wire[cut..])).0,[second.clone()]);
        // readEvents: the wire in chunks of 11 characters.
        let (mut buffer,mut seen)=(String::new(),Vec::new());
        for chunk in wire.as_bytes().chunks(11){
            buffer.push_str(std::str::from_utf8(chunk).unwrap());
            let (views,rest)=parse_events(&buffer);buffer=rest;seen.extend(views);
        }
        assert_eq!(seen,[first,second]);
    }

    #[test]fn each_reply_shows_its_model_device_seconds_and_check_result(){
        let meta=|reply:Value|reply_meta(&reply," · ");
        assert_eq!(meta(json!({"status":"completed","model":"Qwen3-4B","device":"gpu","llm_executed":true,"grounding":{"seconds":2.345,"passed":true}})),
            "Qwen3-4B · GPU · 2.3 s · every sentence passed the checks");
        assert_eq!(meta(json!({"status":"completed","model":"Qwen3-4B","device":"cpu","llm_executed":true,"grounding":{"seconds":14,"passed":false,"template_label":"Template (model output failed verification)"}})),
            "Qwen3-4B · CPU (slower) · 14.0 s · a sentence failed the checks; NetSec template text follows");
        assert_eq!(meta(json!({"status":"completed","model":"Qwen3-4B","device":null,"llm_executed":false,"grounding":{"seconds":15.2,"passed":false,"template_label":"Template (model unavailable)"}})),
            "Qwen3-4B · 15.2 s · model unavailable; NetSec template text");
        // The first sentence failed: no model text was shown, so no device is claimed.
        assert_eq!(meta(json!({"status":"completed","model":"Qwen3-4B","device":null,"llm_executed":false,"grounding":{"seconds":1.5,"passed":false,"template_label":"Template (model output failed verification)"}})),
            "Qwen3-4B · 1.5 s · the model text failed the checks; NetSec template text");
        assert_eq!(meta(json!({"status":"completed","model":"Qwen3-4B","device":"gpu","llm_executed":true,"grounding":{"seconds":60,"passed":false,"template_label":"Template (model unavailable)"}})),
            "Qwen3-4B · GPU · 60.0 s · the model stopped early; NetSec template text follows");
        assert_eq!(meta(json!({"status":"out_of_scope","llm_executed":false,"grounding":{"mode":"application_policy"}})),"");
    }

    #[test]fn fixed_netsec_text_the_explanation_footer_is_labelled_netsec_never_model_or_template(){
        let footer=json!({"text":"XAI shows how the model reached its answer, not whether it is correct.","source":"netsec","part":"footer","violation":null});
        assert_eq!(NETSEC_LABEL,"NetSec text");
        assert_eq!(badge(&footer),"NetSec text");
        let merged=merge_pending(None,view(1,vec![sentence("One."),footer.clone()]));
        assert_eq!(badges(&merged),["Model","NetSec text"]);
        // The footer is shown apart from the answer, once, after it.
        let answer=vec![sentence("One."),sentence_from("Fixed.","template",Some("number: 7")),footer.clone()];
        assert_eq!(split_footer(&answer),(answer[..2].to_vec(),vec![footer]));
        assert_eq!(split_footer(&[sentence("One.")]),(vec![sentence("One.")],vec![]));
    }

    #[test]fn without_a_selected_xai_method_the_explainer_does_not_start_and_says_so(){
        assert_eq!(CHOOSE_XAI,"Choose an XAI method and generate its explanation first; the plain-English explainer only explains a selected XAI result.");
        let base=|extra:Value|{let mut v=json!({"id":"c","revision":0,"messages":[]});for(k,x) in extra.as_object().unwrap(){v[k]=x.clone();}v};
        assert_eq!(xai_required(None),"");
        assert_eq!(xai_required(Some(&base(json!({"xai_method":"shap","xai_required":null})))),"");
        assert_eq!(xai_required(Some(&base(json!({"xai_method":null,"xai_required":"Server text."})))),"Server text.");
        // A context without the field (or with an unknown method and no message) still never starts the explainer.
        assert_eq!(xai_required(Some(&base(json!({})))),CHOOSE_XAI);
        assert_eq!(xai_required(Some(&base(json!({"xai_method":null})))),CHOOSE_XAI);
    }

    // Native-only rules (no JS counterpart): the panel's pure decisions, pinned to Chat.tsx and RevealText.tsx behaviour.

    #[test]fn the_native_meta_line_joins_with_commas_and_tie_seconds_round_like_to_fixed(){
        let reply=json!({"status":"completed","model":"Qwen3-4B","device":"cpu","llm_executed":true,"grounding":{"seconds":0.25,"passed":true}});
        assert_eq!(reply_meta(&reply,", "),"Qwen3-4B, CPU (slower), 0.3 s, every sentence passed the checks");
        assert_eq!(fixed1(0.25),"0.3");assert_eq!(fixed1(0.75),"0.8");assert_eq!(fixed1(-0.25),"-0.3");
        assert_eq!(fixed1(2.345),"2.3");assert_eq!(fixed1(14.0),"14.0");
        assert_eq!(reply_meta(&json!({"status":"completed","device":"npu","llm_executed":true,"grounding":{"passed":true}}),", "),"device unknown, every sentence passed the checks");
    }

    #[test]fn each_run_of_sentences_from_one_source_is_spoken_with_its_label_once(){
        let sentences=[sentence("One."),sentence("Two."),sentence_from("Fixed.","template",Some("deadline: late")),sentence("Three.")];
        assert_eq!(spoken(&sentences),"Model: One. Two. NetSec template, model unavailable: Fixed. Model: Three.");
        // A badge given on arrival wins over the sentence's own source.
        let mut tagged=sentence("Kept.");tagged["badge"]=json!("Template (model output failed verification)");
        assert_eq!(spoken(&[tagged]),"NetSec template, a model sentence failed the evidence check: Kept.");
        assert_eq!(spoken(&[]),"");
    }

    #[test]fn the_running_turn_shows_its_question_then_its_answer_at_the_index_the_finished_reply_takes(){
        let messages=json!([{"role":"user","text":"Why?"},{"role":"assistant","text":"One.","reply":{"status":"completed","sentences":[sentence("One.")]}}]);
        let waiting=json!({"busy":true,"revision":2,"messages":messages,"pending":{"question":"More detail","sentences":[]}});
        let shown=items(&waiting);
        assert_eq!(shown.len(),3);assert!(shown[2].user);assert_eq!(shown[2].text,"More detail");
        assert_eq!(fresh_after_send(&waiting),Some(3));
        let streaming=json!({"busy":true,"revision":2,"messages":messages,"pending":{"question":"More detail","sentences":[sentence("Two.")]}});
        let shown=items(&streaming);
        assert_eq!(shown.len(),4);assert!(!shown[3].user);assert_eq!(shown[3].all_sentences(),[sentence("Two.")]);
        assert_eq!((shown[0].role(),shown[1].role()),("You","Local XAI assistant"));
        assert_eq!(shown[1].all_sentences(),[sentence("One.")]);
        // A gated question is answered at once by the policy: its reply is the last message.
        let gated=json!({"busy":false,"revision":3,"pending":null,"messages":[{"role":"user","text":"Write a poem"},{"role":"assistant","text":"No.","reply":{"status":"out_of_scope"}}]});
        assert_eq!(fresh_after_send(&gated),Some(1));
        assert_eq!(items(&gated)[1].role(),"NetSec scope policy");
        assert_eq!(fresh_after_send(&json!({"busy":false,"messages":[]})),None);
    }

    #[test]fn the_composer_sends_trimmed_questions_of_at_most_300_characters(){
        assert_eq!(sendable("  Why this class?\n"),Some("Why this class?".into()));
        assert_eq!(sendable("   \n "),None);
        assert_eq!(sendable(&"é".repeat(300)),Some("é".repeat(300)));
        assert_eq!(sendable(&"é".repeat(301)),None);
        let mut long="😀".repeat(305);clamp_question(&mut long);assert_eq!(long.chars().count(),300);
        let mut short="Why?".to_owned();clamp_question(&mut short);assert_eq!(short,"Why?");
    }

    #[test]fn a_loaded_context_is_watched_while_busy_and_explained_only_when_asked_new_and_xai_backed(){
        let idle=json!({"id":"c","revision":0,"busy":false,"messages":[],"xai_method":"shap"});
        assert_eq!(after_load(&idle,true),Next::Explain);
        assert_eq!(after_load(&idle,false),Next::Idle);
        let mut busy=idle.clone();busy["busy"]=json!(true);
        assert_eq!(after_load(&busy,true),Next::Watch);
        // A discussion that already has messages is shown as it is.
        let mut talked=idle.clone();talked["messages"]=json!([{"role":"user","text":"Why?"}]);
        assert_eq!(after_load(&talked,true),Next::Idle);
        // No selected XAI method: the explainer never starts.
        let blocked=json!({"id":"c","revision":0,"busy":false,"messages":[],"xai_method":null,"xai_required":"Server text."});
        assert_eq!(after_load(&blocked,true),Next::Idle);
    }

    #[test]fn a_running_turn_times_out_only_after_90_seconds_without_progress(){
        let start=view(1,vec![]);
        let mut watch=Watch::new(&start,100.0);
        assert!(!watch.stalled(189.9));
        // The same view again is no progress.
        assert!(!watch.observe(&start,150.0));assert!(watch.stalled(190.1));
        // A verified sentence is progress and restarts the 90 s.
        assert!(watch.observe(&view(1,vec![sentence("One.")]),180.0));
        assert!(!watch.stalled(269.9));assert!(watch.stalled(270.1));
        // So is a new revision, or a finished message.
        assert!(watch.observe(&view(2,vec![sentence("One.")]),200.0));
        assert!(watch.observe(&json!({"revision":2,"busy":false,"messages":[{"role":"user","text":"Why?"}],"pending":null}),210.0));
        assert_eq!(STALL.as_secs(),90);assert_eq!(POLL.as_millis(),300);
    }

    #[test]fn sentences_reveal_one_after_another_at_a_steady_pace_by_code_points(){
        let mut reveal=Reveal::default();
        let texts=["One.","Two."];
        // The first sentence starts at once; the second waits for it.
        assert_eq!(reveal.step(&texts,10.0),[0,0]);
        assert_eq!(reveal.step(&texts,10.02),[1,0]);
        assert!(!reveal.finished());
        // 55 characters a second: "One." is complete after 0.1 s and the second starts in that same frame.
        assert_eq!(reveal.step(&texts,10.1),[4,0]);
        assert_eq!(reveal.step(&texts,10.12),[4,1]);
        assert_eq!(reveal.step(&texts,11.0),[4,4]);
        assert!(reveal.finished());
        // A sentence that arrives later starts when it arrives.
        assert_eq!(reveal.step(&["One.","Two.","Three."],20.0),[4,4,0]);
        assert_eq!(reveal.step(&["One.","Two.","Three."],20.1),[4,4,5]);
        // Positions count code points.
        let mut emoji=Reveal::default();
        assert_eq!(emoji.step(&["😀😀 ok"],0.0),[0]);assert_eq!(emoji.step(&["😀😀 ok"],1.0),[5]);
        // Long texts speed up so none takes much more than seven seconds.
        assert_eq!(reveal_rate(10),55.0);assert_eq!(reveal_rate(1400),200.0);
        let long="x".repeat(1400);let mut fast=Reveal::default();fast.step(&[long.as_str()],0.0);
        assert_eq!(fast.step(&[long.as_str()],1.0),[200]);assert_eq!(fast.step(&[long.as_str()],7.0),[1400]);
    }

    #[test]fn a_growing_sentence_keeps_its_position_and_a_changed_one_restarts(){
        let mut reveal=Reveal::default();
        reveal.step(&["One."],0.0);
        assert_eq!(reveal.step(&["One."],2.0/55.0+1e-9),[2]);
        // The text grows: it continues from character 2.
        assert_eq!(reveal.step(&["One. Two."],1.0),[2]);
        assert_eq!(reveal.step(&["One. Two."],1.0+3.0/55.0+1e-9),[5]);
        // The text changes: it restarts from the start.
        assert_eq!(reveal.step(&["New text."],2.0),[0]);
    }

    #[test]fn released_characters_fade_in_over_0_6_seconds_and_earlier_ones_are_settled(){
        let mut reveal=Reveal::default();
        let text="x".repeat(200);
        reveal.step(&[text.as_str()],0.0);
        let shown=reveal.step(&[text.as_str()],2.0)[0];assert_eq!(shown,110);
        // The first character was released at 1/55 s: long settled. The last one shown is still fading in.
        assert_eq!(reveal.alpha(0,0,2.0),1.0);
        let last=reveal.alpha(0,shown-1,2.0);assert!((0.0..0.1).contains(&last),"{last}");
        assert!(reveal.alpha(0,shown-1,2.3)>0.4&&reveal.alpha(0,shown-1,2.3)<0.6);
        // Only the fade window (0.6 s of reading plus four characters) is drawn character by character.
        let (first,end)=reveal.fading(0,2.0);
        assert_eq!(end,110);assert_eq!(first,110-((55.0f64*FADE).ceil() as usize+4));
        assert!(reveal.alpha(0,first-1,2.0)>=1.0);
        // An unknown sentence is drawn as it is.
        assert_eq!(reveal.alpha(5,0,2.0),1.0);assert_eq!(reveal.fading(5,2.0),(0,0));
    }

    #[test]fn an_answer_settles_into_plain_text_only_after_its_last_character_has_faded_in(){
        // Two characters at 55/s: both shown by 2/55 s, the last one opaque 0.6 s after that.
        let mut reveal=Reveal::default();
        assert!(!reveal.settled(0.0));
        reveal.step(&["ab"],0.0);assert!(!reveal.finished());assert!(!reveal.settled(0.0));
        reveal.step(&["ab"],0.1);assert!(reveal.finished());
        assert!(!reveal.settled(0.1));assert!(!reveal.settled(2.0/55.0+FADE-0.01));
        assert!(reveal.settled(2.0/55.0+FADE+0.001));
        // A sentence that grows releases new characters and is no longer settled.
        reveal.step(&["ab cd"],1.0);assert!(!reveal.settled(1.0));
        reveal.step(&["ab cd"],2.0);assert!(reveal.settled(2.0));
        // An empty sentence has nothing to fade in.
        let mut empty=Reveal::default();empty.step(&[""],0.0);assert!(empty.settled(0.0));
    }

    #[test]fn the_open_generation_drops_replies_of_an_older_ticket(){
        let mut generation=Generation::default();
        let first=generation.next();assert!(generation.current(first));
        let second=generation.next();
        assert!(!generation.current(first));assert!(generation.current(second));
    }

    #[test]fn the_heading_names_the_model_method_and_pinned_source(){
        let context=json!({"model_label":"XGBoost","method":"shap","source":"analysis"});
        assert_eq!(heading(Some(&context),false),"XGBoost, SHAP, pinned analysis observation");
        assert_eq!(heading(Some(&json!({"model_label":"live77","method":null,"source":"live"})),false),"live77, no XAI method chosen, pinned live window");
        assert_eq!(heading(None,true),"Loading pinned evidence\u{2026}");
        assert_eq!(heading(None,false),"Pinned evidence unavailable");
        assert_eq!(wait_text(Some(&view(1,vec![]))),"Working locally with this evidence\u{2026}");
        assert_eq!(wait_text(Some(&view(1,vec![sentence("One.")]))),"Checking each sentence before it is shown\u{2026}");
    }
}
