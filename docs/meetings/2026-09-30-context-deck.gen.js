const pptxgen = require("pptxgenjs");
const p = new pptxgen();
p.layout = "LAYOUT_WIDE";            // 13.3 x 7.5 in
p.author = "EdgeKV team";
p.title  = "KV Cache Memory for Agents Running Physical Experiments";

// ---- palette: validated with dataviz/scripts/validate_palette.js (all six checks pass)
const INK   = "10323B";   // deep slate-teal: dark slides, titles
const TEAL  = "0891B2";   // primary series / accents
const RUST  = "C0492C";   // second series / "this is where it breaks"
const TINT  = "EFF5F7";   // card fill on light slides
const TINTD = "1B4552";   // card fill on dark slides
const MUTE  = "5A6E78";   // muted ink
const WHITE = "FFFFFF";
const HEAD = "Cambria", BODY = "Calibri";   // both safe-list: true-to-width in QA

const W = 13.3, M = 0.6;

function darkSlide(){ const s = p.addSlide(); s.background = { color: INK }; return s; }
function lightSlide(){ const s = p.addSlide(); s.background = { color: WHITE }; return s; }

function title(s, t, sub, dark, tagged){
  // h fits two lines at 30pt (2 x 30 x 1.22 / 72 = 1.02in); subtitle clears it.
  s.addText(t, { x:M, y:0.32, w:W-2*M, h:1.04, isTextBox:true, margin:0,
    fontFace:HEAD, fontSize:30, bold:true, color: dark?WHITE:INK, lineSpacingMultiple:1.02 });
  // narrowed when a corner pill is present, so long subtitles cannot wrap under it
  if (sub) s.addText(sub, { x:M, y:1.44, w: tagged ? 8.9 : W-2*M, h:0.40, isTextBox:true,
    margin:0, fontFace:BODY, fontSize:14, color: dark?"A8C4CC":MUTE, lineSpacingMultiple:1.05 });
}
// filled circle + label: the deck's one repeated motif
function chip(s, x, y, n, color){
  s.addShape(p.ShapeType.ellipse, { x, y, w:0.42, h:0.42, fill:{color} });
  s.addText(String(n), { x, y, w:0.42, h:0.42, isTextBox:true, margin:0, align:"center",
    valign:"middle", fontFace:BODY, fontSize:13, bold:true, color:WHITE });
}
function card(s, x, y, w, h, fill){
  s.addShape(p.ShapeType.roundRect, { x, y, w, h, rectRadius:0.06,
    fill:{color: fill||TINT}, line:{color: fill||TINT, width:0} });
}

/* ============================ 1. TITLE ============================ */
{ const s = darkSlide();
  s.addText("Managing LLM Memory for Agents That\nRun Physical Experiments",
    { x:M, y:1.75, w:9.6, h:1.9, isTextBox:true, margin:0, fontFace:HEAD, fontSize:40,
      bold:true, color:WHITE, lineSpacingMultiple:1.05 });
  s.addText("Where do today's cache-management strategies stop working, and why",
    { x:M, y:3.75, w:9.6, h:0.4, isTextBox:true, margin:0, fontFace:BODY, fontSize:17, color:"7FB8C7" });
  s.addText("CS 6222  ·  team of four  ·  30 September 2026",
    { x:M, y:6.45, w:8, h:0.3, isTextBox:true, margin:0, fontFace:BODY, fontSize:12, color:"6E939E" });
  s.addText([
    { text:"Everything in this deck is written out in full.\n", options:{ bold:true } },
    { text:"No internal labels, no shorthand. If you have been heads-down on one piece, this is the thread." }
  ], { x:10.45, y:1.75, w:2.3, h:1.6, isTextBox:true, margin:0, fontFace:BODY, fontSize:11.5,
       color:"A8C4CC", lineSpacingMultiple:1.2 });
  s.addNotes("Purpose of this deck: we have four people working on different pieces and the shared thread has gone thin. This walks the whole problem from first principles, names every workload and where it came from, and shows what the final figures will look like.");
}

/* ==================== 2. WHAT IT COSTS TO SERVE AN AGENT ==================== */
{ const s = lightSlide();
  title(s, "What it actually costs to serve an LLM agent",
           "The memory problem exists because of two facts about transformers");
  const rows = [
    ["The model must re-read the whole conversation",
     "To generate the next token, a transformer attends over every earlier token. Servers therefore cache each token's intermediate key and value tensors, so turn eleven does not reprocess turns one through ten from scratch."],
    ["That cache is enormous",
     "For the 7-billion-parameter model we measured, every token of context costs 57 kilobytes of cache. A 90,000-token conversation is about 5 gigabytes — for one agent, at one moment."],
    ["Agents make it worse than chat does",
     "In the real traces we use, the median request carries 88,768 tokens of input and produces 376 tokens of output. That is a 236-to-1 ratio: almost all the cost is re-reading context, not writing an answer."],
  ];
  let y = 1.98;
  rows.forEach((r,i) => {
    card(s, M, y, W-2*M, 1.44);
    chip(s, M+0.28, y+0.28, i+1, TEAL);
    s.addText(r[0], { x:M+0.92, y:y+0.20, w:W-2*M-1.3, h:0.32, isTextBox:true, margin:0,
      fontFace:BODY, fontSize:16, bold:true, color:INK });
    s.addText(r[1], { x:M+0.92, y:y+0.56, w:W-2*M-1.3, h:0.76, isTextBox:true, margin:0,
      fontFace:BODY, fontSize:12.5, color:MUTE, lineSpacingMultiple:1.14 });
    y += 1.62;
  });
  s.addText("So the question every serving system asks is: what do we keep, what do we throw away, and where do we put what we keep?",
    { x:M, y:6.68, w:W-2*M, h:0.3, isTextBox:true, margin:0, fontFace:BODY, fontSize:13,
      italic:true, color:INK });
  s.addNotes("Do not skip this slide even for people who know it. The 236:1 ratio is the reason prefill dominates and therefore the reason caching matters at all.");
}

/* ==================== 3. WHY OUR SETTING IS DIFFERENT ==================== */
{ const s = lightSlide();
  title(s, "Why an autonomous laboratory is not a datacenter",
           "Every published strategy we are studying was designed and measured in the left column");
  const cols = [
    ["In a datacenter", TEAL, [
      "One large GPU, or many, in one rack",
      "Spare memory to spill into is local and fast",
      "A tool call is a function returning in milliseconds to seconds",
      "Many tenants share one big cache",
    ]],
    ["In a self-driving lab", RUST, [
      "Small hardware beside the instruments; the big GPU is elsewhere",
      "Spilling means crossing a network link we measured at 75 megabits per second",
      "A tool call is a physical experiment: minutes to hours",
      "A handful of agents, each holding a very large context",
    ]],
  ];
  cols.forEach((c, ci) => {
    const x = M + ci*(6.2);
    s.addShape(p.ShapeType.roundRect, { x, y:2.02, w:5.9, h:4.0, rectRadius:0.06,
      fill:{ color: ci?"FBF0ED":TINT }, line:{ color: ci?"FBF0ED":TINT, width:0 } });
    s.addShape(p.ShapeType.ellipse, { x:x+0.3, y:2.0, w:0.3, h:0.3, fill:{color:c[1]} });
    s.addText(c[0], { x:x+0.72, y:1.99, w:4.9, h:0.34, isTextBox:true, margin:0,
      fontFace:HEAD, fontSize:19, bold:true, color:INK });
    s.addText(c[2].map((t,i)=>({ text:t, options:{ bullet:true, breakLine: i<c[2].length-1 } })),
      { x:x+0.34, y:2.52, w:5.2, h:3.1, isTextBox:true, margin:0, fontFace:BODY,
        fontSize:13, color:MUTE, paraSpaceAfter:9, lineSpacingMultiple:1.1 });
  });
  s.addText("The gap is not incremental. A tool call in a chemistry lab is three to four orders of magnitude longer than one in a coding assistant.",
    { x:M, y:6.15, w:W-2*M, h:0.6, isTextBox:true, margin:0, fontFace:BODY, fontSize:14,
      bold:true, color:INK });
  s.addNotes("Three to four orders of magnitude is the whole project in one number. Everything downstream follows from it.");
}

/* ==================== 4. THE THREE ASSUMPTIONS ==================== */
{ const s = lightSlide();
  title(s, "The three assumptions we expect to break",
           "Each is load-bearing in at least one published system. We wrote these down before measuring anything.");
  const a = [
    ["Spare memory is cheap to reach",
     "Systems offload a stalled agent's cache to spare memory because moving it is assumed almost free.",
     "Moving a median context across our link takes 9 minutes. Recomputing it from scratch takes 15 seconds.",
     "BREAKS", "strong evidence"],
    ["Stalls are short, so a round trip pays off",
     "If an agent pauses for two seconds, sending its cache away and fetching it back can still be worth it.",
     "Re-timing only the tool calls moved the wasted work from 53% in gaps under 10 seconds to 59% in gaps over an hour.",
     "BREAKS", "good evidence"],
    ["There is one cache, uniformly priced",
     "Whether a block is resident is the only thing that matters — not where it physically sits.",
     "Nothing we have measured so far speaks to this. It needs the parameter sweep that is running now.",
     "UNTESTED", "no evidence either way"],
  ];
  s.addText("What we measured", { x:M+0.92, y:1.92, w:7.5, h:0.24, isTextBox:true, margin:0,
    fontFace:BODY, fontSize:10, bold:true, color:MUTE });
  s.addText("Does the assumption\nsurvive in a lab?", { x:10.2, y:1.80, w:2.1, h:0.42, isTextBox:true,
    margin:0, align:"center", fontFace:BODY, fontSize:10, bold:true, color:MUTE,
    lineSpacingMultiple:1.0 });
  let y = 2.34;
  a.forEach((r,i) => {
    const open = r[3] === "UNTESTED";
    card(s, M, y, W-2*M, 1.48, open ? "F2F4F5" : TINT);
    chip(s, M+0.28, y+0.30, i+1, open ? MUTE : TEAL);
    s.addText(r[0], { x:M+0.92, y:y+0.16, w:7.5, h:0.32, isTextBox:true, margin:0,
      fontFace:BODY, fontSize:15.5, bold:true, color:INK });
    s.addText(r[1], { x:M+0.92, y:y+0.52, w:7.5, h:0.30, isTextBox:true, margin:0,
      fontFace:BODY, fontSize:12, color:MUTE });
    s.addText(r[2], { x:M+0.92, y:y+0.86, w:7.5, h:0.52, isTextBox:true, margin:0,
      fontFace:BODY, fontSize:11.5, bold:true, color: open ? MUTE : RUST,
      lineSpacingMultiple:1.08 });
    // verdict reads on the ASSUMPTION, not on our claim -- the ambiguity this fixes
    s.addShape(p.ShapeType.roundRect, { x:10.2, y:y+0.42, w:2.1, h:0.36, rectRadius:0.08,
      fill:{ color: open ? "EDF1F3" : "FBE6E1" }, line:{ color: open ? "EDF1F3" : "FBE6E1", width:0 } });
    s.addText(r[3], { x:10.2, y:y+0.42, w:2.1, h:0.36, isTextBox:true, margin:0, align:"center",
      valign:"middle", fontFace:BODY, fontSize:12, bold:true, color: open ? MUTE : "9E3A20" });
    s.addText(r[4], { x:10.2, y:y+0.80, w:2.1, h:0.26, isTextBox:true, margin:0, align:"center",
      fontFace:BODY, fontSize:9, italic:true, color:MUTE });
    y += 1.56;
  });
  s.addNotes("Read the right-hand column as a verdict on the ASSUMPTION, not on us: BREAKS means the published assumption does not hold in a lab, which is our claim. An earlier version of this slide said 'Supported', which read as the assumption being vindicated -- the exact opposite. Writing predictions down before measuring is why we can claim anything at all. Row three is honest: nothing measured so far speaks to it.");
}

/* ==================== 5. WORKLOAD PROVENANCE ==================== */
{ const s = lightSlide();
  title(s, "The workloads: where every trace comes from",
           "We do not use synthetic data where real data exists. Four independent sources, all publicly released.");
  const hdr = ["Trace", "What it is", "Size", "Licence", "Why we use it"];
  const rows = [
    ["Claude Code sessions\n(released by SemiAnalysis)", "Real coding-agent sessions: request timings, token counts, cache block identities", "393 sessions\n68,266 requests", "Apache 2.0", "Our primary trace. Real idle gaps and real context growth"],
    ["Mooncake traces\n(released with a 2025 storage paper)", "Agent and conversation serving traces from a production cache system", "35,639 requests", "Apache 2.0", "Different block size and hashing — guards against results that are really about one trace"],
    ["TraceLab\n(University of Washington)", "Coding-agent rounds with per-tool-call latency measurements", "665,453 rounds\n743,819 tool calls", "CC BY 4.0", "The only source of measured tool-call durations. Sets our timing model"],
    ["CacheWise traces\n(UW and UVA)", "A third independent coding-agent trace", "12 projects", "none stated", "Third opinion — but unusable in anything published until they add a licence"],
  ];
  const colW = [2.55, 3.25, 1.35, 1.1, 3.85];
  let x = M;
  hdr.forEach((h,i) => {
    s.addText(h, { x, y:1.98, w:colW[i], h:0.3, isTextBox:true, margin:0, fontFace:BODY,
      fontSize:11.5, bold:true, color:INK });
    x += colW[i];
  });
  let y = 2.34;
  rows.forEach((r, ri) => {
    if (ri % 2 === 0) card(s, M-0.08, y-0.06, W-2*M+0.16, 1.12);
    x = M;
    r.forEach((cell,i) => {
      s.addText(cell, { x, y:y, w:colW[i]-0.14, h:1.0, isTextBox:true, margin:0, fontFace:BODY,
        fontSize:10.5, color: i===0?INK:MUTE, bold: i===0, lineSpacingMultiple:1.08 });
      x += colW[i];
    });
    y += 1.18;
  });
  s.addText("All four are coding agents. None is a laboratory. That gap is the next slide.",
    { x:M, y:6.85, w:W-2*M, h:0.3, isTextBox:true, margin:0, fontFace:BODY, fontSize:12.5,
      italic:true, color:RUST });
  s.addNotes("The missing licence on the fourth trace is a real blocker, not paperwork: we cannot publish anything derived from it until they respond.");
}

/* ==================== 6. BRIDGING TO THE LAB ==================== */
{ const s = lightSlide();
  title(s, "How we get a laboratory workload without a laboratory",
           "Two approaches, deliberately different, so neither has to carry the argument alone");
  card(s, M, 1.74, 6.0, 4.35);
  s.addShape(p.ShapeType.ellipse, { x:M+0.3, y:1.96, w:0.3, h:0.3, fill:{color:TEAL} });
  s.addText("Approach one: re-time a real trace", { x:M+0.72, y:2.10, w:5.0, h:0.32, isTextBox:true,
    margin:0, fontFace:HEAD, fontSize:17, bold:true, color:INK });
  s.addText("Keep every structural property of a real coding-agent trace — how context grows, how work branches, how deep prefixes are reused — and change only how long each tool call takes. One variable moves.",
    { x:M+0.34, y:2.62, w:5.3, h:0.86, isTextBox:true, margin:0, fontFace:BODY, fontSize:12,
      color:MUTE, lineSpacingMultiple:1.14 });
  const reg = [["as collected","0.1 s – 10 s","file read, test run"],
               ["fast lab step","30 s – 2 min","liquid handling, plate transfer"],
               ["medium lab step","2 – 20 min","imaging, chromatography"],
               ["slow lab step","20 min – 4 h","a synthesis step, a reaction"]];
  let yy = 3.90;
  s.addText([{text:"Regime",options:{bold:true}},{text:"          Tool-call length",options:{bold:true}}],
    { x:M+0.34, y:3.62, w:5.3, h:0.24, isTextBox:true, margin:0, fontFace:BODY, fontSize:10.5, color:INK });
  reg.forEach(r => {
    s.addText(r[0], { x:M+0.34, y:yy, w:1.6, h:0.24, isTextBox:true, margin:0, fontFace:BODY, fontSize:10.5, color:INK });
    s.addText(r[1], { x:M+1.98, y:yy, w:1.4, h:0.24, isTextBox:true, margin:0, fontFace:BODY, fontSize:10.5, bold:true, color:TEAL });
    s.addText(r[2], { x:M+3.36, y:yy, w:2.3, h:0.24, isTextBox:true, margin:0, fontFace:BODY, fontSize:10, color:MUTE });
    yy += 0.31;
  });
  s.addText("Durations are taken from measured tool latencies and from the autonomous-lab literature, not invented.",
    { x:M+0.34, y:5.68, w:5.3, h:0.38, isTextBox:true, margin:0, fontFace:BODY, fontSize:10, italic:true, color:MUTE });

  card(s, 6.9, 1.74, 5.8, 4.35, "FBF0ED");
  s.addShape(p.ShapeType.ellipse, { x:7.2, y:1.96, w:0.3, h:0.3, fill:{color:RUST} });
  s.addText("Approach two: build a lab agent", { x:7.62, y:2.10, w:4.8, h:0.32, isTextBox:true,
    margin:0, fontFace:HEAD, fontSize:17, bold:true, color:INK });
  s.addText("A language model actually plans and runs a chemistry protocol — a Grignard reaction workup — against simulated instruments that contend for shared equipment, with a human sign-off gate in the middle.",
    { x:7.24, y:2.62, w:5.2, h:0.96, isTextBox:true, margin:0, fontFace:BODY, fontSize:12,
      color:MUTE, lineSpacingMultiple:1.14 });
  const facts = [
    "Two agents ran concurrently and genuinely competed for the heater-chiller",
    "Seven planning rounds each; roughly two hours of real protocol time per run",
    "Emits the same trace format our simulator already consumes",
    "We are treating it as realistic on judgement rather than a formal structural check",
  ];
  s.addText(facts.map((t,i)=>({ text:t, options:{ bullet:true, breakLine: i<facts.length-1 } })),
    { x:7.24, y:3.78, w:5.2, h:2.1, isTextBox:true, margin:0, fontFace:BODY, fontSize:11.5,
      color:MUTE, paraSpaceAfter:8, lineSpacingMultiple:1.1 });
  s.addNotes("Malhar built approach two. The open question on it is the acceptance check: its structural statistics have to match the real measured traces, or it is a hand-written synthetic and we said we would not rely on those.");
}

/* ==================== 7. THE PUBLISHED STRATEGIES ==================== */
{ const s = lightSlide();
  title(s, "The strategies published so far, and what each assumes",
           "These are what we are testing. Two of the four have released no code, so we reimplement their policies.");
  const sys = [
    ["Offload during the pause",
     "When an agent stalls on a tool call, move its cache out of GPU memory, then fetch it back just before the agent returns.",
     "Assumes the round trip is cheaper than recomputing, and that spare memory is nearby.",
     "no code released",
     "TokenCake", "arXiv 2510.18586", "Peking University + Alibaba"],
    ["Learn what the agent does next",
     "Watch how the agent moves between steps, and use that to decide what to keep and what to fetch ahead of time.",
     "Assumes a prefetch arrives before it is needed — which needs a fast path to wherever the cache went.",
     "no code released",
     "CacheScout", "arXiv 2608.14624", "UC Santa Cruz, U. Washington, U. Chicago"],
    ["Expire caches on a timer",
     "Throw away anything untouched for five minutes, on the theory that idle sessions are wasting space.",
     "Assumes five minutes is a long idle gap.",
     "preview released",
     "CacheTTL / Continuum", "arXiv 2511.02230", ""],
    ["Predict evictions from prefixes",
     "Use the shape of shared prefixes to schedule and to guess which blocks will not be needed.",
     "Assumes contention between requests, not within one request.",
     "traces only",
     "CacheWise", "arXiv 2606.16824", "U. Washington + U. Virginia"],
  ];
  const cw = 2.95, gap = 0.22;
  sys.forEach((r,i) => {
    const x = M + i*(cw+gap);
    s.addShape(p.ShapeType.roundRect, { x, y:2.04, w:cw, h:4.15, rectRadius:0.06,
      fill:{color:TINT}, line:{color:TINT, width:0} });
    chip(s, x+0.24, y=2.02, i+1, TEAL);
    s.addText(r[0], { x:x+0.22, y:2.62, w:cw-0.44, h:0.62, isTextBox:true, margin:0,
      fontFace:HEAD, fontSize:14.5, bold:true, color:INK, lineSpacingMultiple:1.05 });
    s.addText(r[1], { x:x+0.22, y:3.28, w:cw-0.44, h:1.1, isTextBox:true, margin:0,
      fontFace:BODY, fontSize:11, color:MUTE, lineSpacingMultiple:1.12 });
    s.addText("What it takes for granted", { x:x+0.22, y:4.42, w:cw-0.44, h:0.22, isTextBox:true,
      margin:0, fontFace:BODY, fontSize:9.5, bold:true, color:INK });
    s.addText(r[2], { x:x+0.22, y:4.66, w:cw-0.44, h:0.86, isTextBox:true, margin:0,
      fontFace:BODY, fontSize:10.5, color:RUST, lineSpacingMultiple:1.12 });
    // provenance: the deck drops internal shorthand, but a published system still
    // needs its citation or nobody can go and read it
    s.addText(r[4], { x:x+0.22, y:5.52, w:cw-0.44, h:0.24, isTextBox:true, margin:0,
      fontFace:BODY, fontSize:11, bold:true, color:INK });
    s.addText(r[5] + (r[6] ? "\n" + r[6] : ""), { x:x+0.22, y:5.76, w:cw-0.44, h:0.46,
      isTextBox:true, margin:0, fontFace:BODY, fontSize:8.5, color:MUTE, lineSpacingMultiple:1.05 });
    s.addText(r[3], { x:x+0.22, y:6.24, w:cw-0.44, h:0.22, isTextBox:true, margin:0,
      fontFace:BODY, fontSize:8.5, italic:true, color: r[3]==="no code released" ? RUST : MUTE });
  });
  s.addText("Because two of these exist only as papers, we rebuild each policy against one shared interface and run them on identical traces. A rebuilt policy must first reproduce its own published number before we are allowed to test it in our setting.",
    { x:M, y:6.68, w:W-2*M, h:0.6, isTextBox:true, margin:0, fontFace:BODY, fontSize:12,
      color:INK, lineSpacingMultiple:1.12 });
  s.addNotes("The rule in the last paragraph is the single most important methodological control we have. Without it, 'their system fails in our setting' is indistinguishable from 'we implemented it wrong'.");
}

/* ==================== 8. THE BASELINE TO BEAT ==================== */
{ const s = lightSlide();
  title(s, "The baseline to beat: throw away the oldest thing",
           "Every production system ships this. It is much harder to beat than the literature suggests.");
  card(s, M, 1.78, 5.85, 2.05);
  s.addText("What it does", { x:M+0.34, y:1.96, w:5.2, h:0.28, isTextBox:true, margin:0,
    fontFace:BODY, fontSize:13, bold:true, color:INK });
  s.addText("When memory is full, discard the least recently used block that nothing else depends on. No prediction, no knowledge of the agent. This is what the two most widely used open-source serving systems both do by default.",
    { x:M+0.34, y:2.28, w:5.2, h:1.4, isTextBox:true, margin:0, fontFace:BODY, fontSize:12,
      color:MUTE, lineSpacingMultiple:1.14 });

  card(s, 6.85, 1.78, 5.85, 2.05, "FBF0ED");
  s.addText("What happened when someone tried to beat it", { x:7.19, y:1.96, w:5.2, h:0.28,
    isTextBox:true, margin:0, fontFace:BODY, fontSize:13, bold:true, color:INK });
  s.addText("A published study tried four cleverer strategies on real coding-agent traces. None beat it. The best came within one percent; the others were far worse. A five-minute timer never even fired, because the simple rule always freed memory first.",
    { x:7.19, y:2.28, w:5.2, h:1.4, isTextBox:true, margin:0, fontFace:BODY, fontSize:12,
      color:MUTE, lineSpacingMultiple:1.14 });

  s.addText("We reproduced that study exactly before changing anything — same cache hit rates, same eviction counts, to the digit.",
    { x:M, y:4.05, w:W-2*M, h:0.3, isTextBox:true, margin:0, fontFace:BODY, fontSize:13,
      bold:true, color:INK });

  const stats = [["93.9%","cache hit rate the simple rule achieves"],
                 ["−1.0%","best that any cleverer strategy managed"],
                 ["0.03 pt","how closely our simulator matches a real server"]];
  stats.forEach((st,i) => {
    const x = M + i*4.1;
    s.addShape(p.ShapeType.roundRect, { x, y:4.55, w:3.85, h:1.5, rectRadius:0.06,
      fill:{color:i===1?"FBF0ED":TINT}, line:{color:i===1?"FBF0ED":TINT, width:0} });
    s.addText(st[0], { x:x+0.25, y:4.72, w:3.4, h:0.7, isTextBox:true, margin:0, fontFace:HEAD,
      fontSize:38, bold:true, color:i===1?RUST:TEAL });
    s.addText(st[1], { x:x+0.25, y:5.48, w:3.4, h:0.44, isTextBox:true, margin:0, fontFace:BODY,
      fontSize:11, color:MUTE, lineSpacingMultiple:1.1 });
  });
  s.addText("This is why the bar is 'beats the simple rule', not 'beats the previous paper'.",
    { x:M, y:6.32, w:W-2*M, h:0.3, isTextBox:true, margin:0, fontFace:BODY, fontSize:12.5,
      italic:true, color:INK });
  s.addNotes("Reproducing the negative result in week one is what keeps us honest. It also means a modest win is not interesting — we need a regime change, not a few points.");
}

/* ============ chart frame defaults: quiet the PowerPoint default look ============ */
const AX = {
  catAxisLabelColor: MUTE, valAxisLabelColor: MUTE,
  catAxisLabelFontFace: BODY, valAxisLabelFontFace: BODY,
  catAxisLabelFontSize: 11, valAxisLabelFontSize: 11,
  valGridLine: { color: "E3E9EC", size: 1 },
  catGridLine: { style: "none" },
  chartColors: [TEAL, RUST],
  dataLabelFontFace: BODY, dataLabelFontSize: 10, dataLabelColor: INK,
  showTitle: false,
};
function measuredTag(s, text){
  s.addShape(p.ShapeType.roundRect, { x:10.55, y:1.46, w:2.15, h:0.32, rectRadius:0.08,
    fill:{color:"E7F3F6"}, line:{color:"E7F3F6", width:0} });
  s.addText(text, { x:10.55, y:1.46, w:2.15, h:0.32, isTextBox:true, margin:0, align:"center",
    valign:"middle", fontFace:BODY, fontSize:10, bold:true, color:"0A6A85" });
}
function illustrativeTag(s){
  s.addShape(p.ShapeType.roundRect, { x:9.75, y:1.46, w:2.95, h:0.32, rectRadius:0.08,
    fill:{color:"FBE6E1"}, line:{color:"FBE6E1", width:0} });
  s.addText("ILLUSTRATIVE — not results yet", { x:9.75, y:1.46, w:2.95, h:0.32, isTextBox:true,
    margin:0, align:"center", valign:"middle", fontFace:BODY, fontSize:10, bold:true, color:"9E3A20" });
}

/* ========== 9. MEASURED: fetching the cache vs just recomputing it ========== */
{ const s = lightSlide();
  title(s, "Measured: fetching a cache back costs far more than recomputing it",
           "Time to move a context's cache across our measured network link, against time to simply reprocess it", false, true);
  measuredTag(s, "MEASURED");
  s.addChart(p.ChartType.bar, [
    { name:"Fetch it back across the link", labels:["8,000 tokens","32,000 tokens","88,768 tokens\n(median request)","204,288 tokens\n(90th percentile)"],
      values:[49, 197, 545, 1255] },
    { name:"Reprocess it on the GPU", labels:["8,000 tokens","32,000 tokens","88,768 tokens\n(median request)","204,288 tokens\n(90th percentile)"],
      values:[0.7, 3.6, 15.2, 61.7] },
  ], { x:M, y:2.02, w:7.7, h:4.1, ...AX,
       barDir:"col", barGrouping:"clustered", barGapWidthPct:55,
       showValue:true, dataLabelPosition:"outEnd", dataLabelFormatCode:'#,##0"s"',
       showLegend:true, legendPos:"b", legendFontFace:BODY, legendFontSize:11, legendColor:MUTE,
       valAxisTitle:"seconds (log scale)", showValAxisTitle:true, valAxisTitleFontSize:11,
       valAxisTitleColor:MUTE, valAxisTitleFontFace:BODY, valAxisLogScale:true });
  card(s, 8.55, 1.96, 4.15, 4.05, "FBF0ED");
  s.addText("Read this as", { x:8.85, y:2.14, w:3.6, h:0.26, isTextBox:true, margin:0,
    fontFace:BODY, fontSize:11, bold:true, color:INK });
  s.addText([
    { text:"9 minutes\n", options:{ fontSize:27, bold:true, color:RUST, fontFace:HEAD, breakLine:true } },
    { text:"to fetch the median request's cache back over the link we measured to the cluster.\n\n", options:{ fontSize:11.5, color:MUTE, breakLine:true } },
    { text:"15 seconds\n", options:{ fontSize:27, bold:true, color:TEAL, fontFace:HEAD, breakLine:true } },
    { text:"to throw it away and reprocess the same context from scratch.\n\n", options:{ fontSize:11.5, color:MUTE, breakLine:true } },
    { text:"The link would have to get roughly fifty times faster before sending the cache away is worth it.", options:{ fontSize:11.5, bold:true, color:INK } },
  ], { x:8.85, y:2.44, w:3.6, h:3.45, isTextBox:true, margin:0, fontFace:BODY, lineSpacingMultiple:1.06 });
  s.addText("Link measured over the university VPN to both clusters: 75 and 79 megabits per second downstream, 14 and 17 ms round trip. Cache size uses the 57 kilobytes per token we measured on the cluster's GPU. Because the link was measured through a VPN tunnel it is probably pessimistic — which flatters our argument, so it is worth re-measuring on campus.",
    { x:M, y:6.15, w:W-2*M, h:0.75, isTextBox:true, margin:0, fontFace:BODY, fontSize:10,
      color:MUTE, lineSpacingMultiple:1.14 });
  s.addNotes("Both numbers are measured, not modelled. The fifty-times figure is the one to remember: it is why 'discard and recompute' becomes the right move, which every published system treats as failure.");
}

/* ========== 10. MEASURED: where the wasted work sits in time ========== */
{ const s = lightSlide();
  title(s, "Measured: lab timescales move the waste somewhere else entirely",
           "Share of all wasted reprocessing, grouped by how long the agent had been idle beforehand", false, true);
  measuredTag(s, "MEASURED");
  const labels = ["under 10 s","10–60 s","1–5 min","5–30 min","30–60 min","over an hour"];
  s.addChart(p.ChartType.bar, [
    { name:"Coding agent, as collected", labels, values:[53.0, 8.0, 14.4, 4.9, 1.4, 2.8] },
    { name:"Same trace, lab-length tool calls", labels, values:[0.0, 0.0, 0.0, 10.3, 22.9, 59.3] },
  ], { x:M, y:2.06, w:7.7, h:4.05, ...AX,
       barDir:"col", barGrouping:"clustered", barGapWidthPct:45,
       showValue:true, dataLabelPosition:"outEnd", dataLabelFormatCode:'0"%"',
       showLegend:true, legendPos:"b", legendFontFace:BODY, legendFontSize:11, legendColor:MUTE,
       valAxisTitle:"share of wasted reprocessing (%)", showValAxisTitle:true,
       valAxisTitleFontSize:11, valAxisTitleColor:MUTE, valAxisTitleFontFace:BODY,
       valAxisMaxVal:70 });
  card(s, 8.55, 1.94, 4.15, 3.85);
  s.addText("Why this one matters most", { x:8.85, y:2.12, w:3.6, h:0.26, isTextBox:true,
    margin:0, fontFace:BODY, fontSize:11, bold:true, color:INK });
  s.addText([
    { text:"A five-minute expiry timer is a real setting in deployed systems. On coding traces it governs ", options:{ fontSize:11.5, color:MUTE } },
    { text:"9%", options:{ fontSize:11.5, bold:true, color:INK } },
    { text:" of wasted work — and in practice never fires at all, because memory pressure always frees space first.\n\n", options:{ fontSize:11.5, color:MUTE, breakLine:true } },
    { text:"At lab timescales the same timer governs ", options:{ fontSize:11.5, color:MUTE } },
    { text:"65% to 93%", options:{ fontSize:11.5, bold:true, color:RUST } },
    { text:" of it.\n\n", options:{ fontSize:11.5, color:MUTE, breakLine:true } },
    { text:"Nothing about the network changed. There is no network in this experiment at all — only how long a tool call takes.", options:{ fontSize:11.5, bold:true, color:INK } },
  ], { x:8.85, y:2.44, w:3.6, h:3.2, isTextBox:true, margin:0, fontFace:BODY, lineSpacingMultiple:1.12 });
  s.addText("Robust to how we separate a genuine tool call from a human pause: the figure moves by at most five points across five different thresholds, and the coding-agent baseline does not move at all.",
    { x:M, y:6.15, w:W-2*M, h:0.5, isTextBox:true, margin:0, fontFace:BODY, fontSize:10,
      color:MUTE, lineSpacingMultiple:1.14 });
  s.addNotes("This is the cleanest evidence that our angle is about the lab timescale and not merely about a slow network — because there is no network in this measurement.");
}

/* ========== 11. MEASURED: memory vs hit rate, and where real devices land ========== */
{ const s = lightSlide();
  title(s, "Measured: how much memory the workload actually wants",
           "Cache hit rate against available memory, with the devices we would realistically deploy on marked", false, true);
  measuredTag(s, "MEASURED");
  s.addChart(p.ChartType.line, [
    { name:"Cache hit rate", labels:["3.7","7.3","15","22","29","44","59","73","110","184","294"],
      values:[20.5, 33.3, 46.6, 54.9, 60.8, 69.2, 75.6, 80.1, 87.2, 92.3, 94.4] },
  ], { x:M, y:2.06, w:7.7, h:4.0, ...AX,
       lineSize:3, lineSmooth:false, showLegend:false,
       lineDataSymbol:"circle", lineDataSymbolSize:8,
       valAxisTitle:"cache hit rate (%)", showValAxisTitle:true, valAxisTitleFontSize:11,
       valAxisTitleColor:MUTE, valAxisTitleFontFace:BODY,
       catAxisTitle:"memory given to the cache (gigabytes)", showCatAxisTitle:true,
       catAxisTitleFontSize:11, catAxisTitleColor:MUTE, catAxisTitleFontFace:BODY,
       valAxisMinVal:0, valAxisMaxVal:100 });
  card(s, 8.55, 1.94, 4.15, 3.85);
  s.addText("Where real hardware lands", { x:8.85, y:2.12, w:3.6, h:0.26, isTextBox:true,
    margin:0, fontFace:BODY, fontSize:11, bold:true, color:INK });
  s.addText("Find each budget on the axis at left; the curve gives the hit rate.",
    { x:8.85, y:2.36, w:3.6, h:0.34, isTextBox:true, margin:0, fontFace:BODY, fontSize:9.5,
      italic:true, color:MUTE, lineSpacingMultiple:1.05 });
  // three columns so the row is a lookup: device -> its budget on the x-axis -> hit rate
  s.addText("left for the cache", { x:10.45, y:2.72, w:1.1, h:0.22, isTextBox:true, margin:0,
    align:"right", fontFace:BODY, fontSize:8.5, color:MUTE });
  s.addText("hit rate", { x:11.6, y:2.72, w:0.85, h:0.22, isTextBox:true, margin:0, align:"right",
    fontFace:BODY, fontSize:8.5, color:MUTE });
  const dev = [["Small edge board, 8 GB","4 GB","~22%",RUST],
               ["Desktop GPU, 24 GB","8 GB","~35%",RUST],
               ["Large edge board, 64 GB","40 GB","~67%",TEAL],
               ["Datacenter GPU, 80 GB","64 GB","~77%",TEAL],
               ["Eight datacenter GPUs","560 GB","~94%",TEAL]];
  let dy = 2.98;
  dev.forEach(d => {
    s.addShape(p.ShapeType.ellipse, { x:8.87, y:dy+0.055, w:0.16, h:0.16, fill:{color:d[3]} });
    s.addText(d[0], { x:9.13, y:dy, w:1.35, h:0.26, isTextBox:true, margin:0, fontFace:BODY,
      fontSize:9.5, color:MUTE });
    s.addText(d[1], { x:10.45, y:dy, w:1.1, h:0.26, isTextBox:true, margin:0, align:"right",
      fontFace:BODY, fontSize:10, color:INK });
    s.addText(d[2], { x:11.6, y:dy, w:0.85, h:0.26, isTextBox:true, margin:0, align:"right",
      fontFace:BODY, fontSize:10.5, bold:true, color:d[3] });
    dy += 0.36;
  });
  s.addText("Two of these cannot serve the workload at all: a single request's cache is bigger than the whole device budget for 69% of requests on the 8 GB board and 31% on the desktop GPU. No eviction strategy can fix that — there is nothing to evict that would make room.",
    { x:8.85, y:4.68, w:3.6, h:1.05, isTextBox:true, margin:0, fontFace:BODY, fontSize:10.5,
      bold:true, color:INK, lineSpacingMultiple:1.12 });
  s.addText("One line because this is one measurement: how well the simple rule does as you give it more memory. A second line would need a second measurement — running a model with different cache geometry would give one, and is on our list. Sizes here use the 57 kilobytes per token we measured; a comparable model measured 2.3 times larger, which slides every device along this curve, so a memory size means nothing unless the model is named.",
    { x:M, y:6.18, w:7.7, h:0.75, isTextBox:true, margin:0, fontFace:BODY, fontSize:10,
      color:MUTE, lineSpacingMultiple:1.12 });
  s.addNotes("The infeasibility point on the right changes what Phase Two can even be about for small devices: their problem is not eviction, it is that one request does not fit.");
}

/* ========== 11b. WHY THE MEASUREMENTS BREAK THE ASSUMPTIONS ========== */
{ const s = lightSlide();
  title(s, "Why those numbers break the assumptions",
           "In each case the strategy does not get less effective — it starts choosing the wrong action, confidently");

  // -- assumption one: a cost inversion, shown as a two-column comparison
  card(s, M, 2.02, 6.05, 2.62);
  s.addShape(p.ShapeType.ellipse, { x:M+0.28, y:2.22, w:0.3, h:0.3, fill:{color:RUST} });
  s.addText("Spare memory is cheap to reach", { x:M+0.7, y:2.21, w:5.1, h:0.3, isTextBox:true,
    margin:0, fontFace:BODY, fontSize:14.5, bold:true, color:INK });
  s.addText("The strategy offloads because it assumes moving beats rebuilding. That was never a claim that moving is fast — only that it is cheaper than the alternative.",
    { x:M+0.32, y:2.56, w:5.4, h:0.52, isTextBox:true, margin:0, fontFace:BODY, fontSize:10.5,
      color:MUTE, lineSpacingMultiple:1.1 });
  const t1 = [["","in a datacenter","on our link"],
              ["move 5 GB out and back","0.4 s","18 min"],
              ["throw it away, rebuild","15 s","15 s"],
              ["so the cheaper action is","move — 40x","rebuild — 72x"]];
  let ty = 3.20;
  t1.forEach((r, ri) => {
    const head = ri === 0, last = ri === 3;
    s.addText(r[0], { x:M+0.32, y:ty, w:2.6, h:0.28, isTextBox:true, margin:0, fontFace:BODY,
      fontSize:10.5, bold:last, color: head?MUTE:INK });
    s.addText(r[1], { x:M+2.95, y:ty, w:1.35, h:0.28, isTextBox:true, margin:0, align:"right",
      fontFace:BODY, fontSize:10.5, bold:head||last, color: last?TEAL:(head?MUTE:INK) });
    s.addText(r[2], { x:M+4.35, y:ty, w:1.4, h:0.28, isTextBox:true, margin:0, align:"right",
      fontFace:BODY, fontSize:10.5, bold:head||last, color: last?RUST:(head?MUTE:INK) });
    ty += 0.31;
  });
  s.addText("The link is about 2,900 times slower than the internal bus the assumption was built on. That is enough to flip which action is correct — and the strategy cannot tell.",
    { x:M+0.32, y:4.30, w:5.4, h:0.30, isTextBox:true, margin:0, fontFace:BODY, fontSize:10.5,
      bold:true, color:INK });

  // -- assumption two: breaks twice, for different reasons
  card(s, 7.0, 2.02, 5.7, 2.62);
  s.addShape(p.ShapeType.ellipse, { x:7.28, y:2.22, w:0.3, h:0.3, fill:{color:RUST} });
  s.addText("Stalls are short, so a round trip pays off", { x:7.7, y:2.21, w:4.8, h:0.3,
    isTextBox:true, margin:0, fontFace:BODY, fontSize:14.5, bold:true, color:INK });
  s.addText("The mechanism has two halves: free the memory, then fetch it back. The bet is that the stall hides the fetch. It fails at both ends of the range, for different reasons.",
    { x:7.32, y:2.56, w:5.1, h:0.52, isTextBox:true, margin:0, fontFace:BODY, fontSize:10.5,
      color:MUTE, lineSpacingMultiple:1.1 });
  const halves = [
    ["At coding speeds", "the waste is not in the stalls at all — 53% of it sits in gaps under ten seconds, tight tool loops that never go idle. There is almost nothing for the mechanism to act on."],
    ["At lab speeds", "the waste does move into the long gaps, so now there is something to act on. But fetching back costs nine minutes where discarding costs fifteen seconds of rebuild at the end of an hour-long wait."],
  ];
  let hy = 3.18;
  halves.forEach(h => {
    s.addText(h[0], { x:7.32, y:hy, w:1.42, h:0.5, isTextBox:true, margin:0, fontFace:BODY,
      fontSize:10.5, bold:true, color:RUST });
    s.addText(h[1], { x:8.80, y:hy, w:3.6, h:0.58, isTextBox:true, margin:0, fontFace:BODY,
      fontSize:10, color:MUTE, lineSpacingMultiple:1.08 });
    hy += 0.62;
  });
  s.addText("So the regime where the mechanism finally has work to do is exactly the regime where something simpler beats it.",
    { x:7.32, y:4.30, w:5.1, h:0.30, isTextBox:true, margin:0, fontFace:BODY, fontSize:10.5,
      bold:true, color:INK });

  // -- assumption three: what would break it
  card(s, M, 4.80, W-2*M, 1.42, "F2F4F5");
  s.addShape(p.ShapeType.ellipse, { x:M+0.28, y:5.00, w:0.3, h:0.3, fill:{color:MUTE} });
  s.addText("One cache, uniformly priced — untested, and here is the test", { x:M+0.7, y:4.99,
    w:7.0, h:0.3, isTextBox:true, margin:0, fontFace:BODY, fontSize:14.5, bold:true, color:INK });
  s.addText("Every strategy here ranks blocks by a single number — how recently used, how likely to be needed again. If all blocks cost the same to reach, one ranking is enough. Once the cache is spread across memory, local disk and a remote machine, the same block is worth different amounts depending where it sits, so one ranking is provably not enough.",
    { x:M+0.32, y:5.34, w:8.4, h:0.72, isTextBox:true, margin:0, fontFace:BODY, fontSize:10.5,
      color:MUTE, lineSpacingMultiple:1.1 });
  s.addText([
    { text:"The experiment that settles it\n", options:{ bold:true, color:INK, breakLine:true } },
    { text:"Run a strategy that knows where each block lives against one that only knows whether it is present, at the same memory budget. If the location-blind one loses, the assumption is dead.", options:{ color:MUTE } },
  ], { x:9.1, y:5.02, w:3.6, h:1.05, isTextBox:true, margin:0, fontFace:BODY, fontSize:10,
       lineSpacingMultiple:1.08 });

  s.addText("None of this says the published work is careless. Every one of these choices is correct in the setting it was measured in. The claim is narrower and more useful: the setting is doing more of the work than the papers state, and moving to a laboratory changes the answer rather than the margin.",
    { x:M, y:6.42, w:W-2*M, h:0.62, isTextBox:true, margin:0, fontFace:BODY, fontSize:11.5,
      italic:true, color:INK, lineSpacingMultiple:1.12 });
  s.addNotes("This is the slide to slow down on. The word that matters is inversion: the strategies are not mistuned, they are making a choice that was right in a datacenter and is wrong in a lab, and nothing in them can detect the difference. The last line matters too -- we are not claiming anyone was sloppy.");
}

/* ========== 12. TARGET FIGURE ONE: the phase diagram ========== */
{ const s = lightSlide();
  title(s, "Target figure one: where each strategy stops beating the simple rule",
           "This is the headline deliverable. Built as a grid because the answer is a region, not a number.", false, true);
  illustrativeTag(s);
  const rows = ["over an hour","20–60 min","2–20 min","30 s – 2 min","seconds"];
  const cols = ["10 Mb/s","75 Mb/s\n(measured)","100 Mb/s","1 Gb/s","local memory"];
  // 0 = loses to the simple rule, 1 = indistinguishable, 2 = beats it
  const grid = [[0,0,0,0,2],[0,0,0,1,2],[0,0,1,1,2],[0,1,1,2,2],[1,1,2,2,2]];
  const cellW = 1.42, cellH = 0.64, gx = M+1.95, gy = 2.46;
  const fills = ["F3D6CE", "EDF1F3", "CFE8EF"];
  const inks  = [RUST, MUTE, "0A6A85"];
  const words = ["loses","same","beats"];
  cols.forEach((c,j) => s.addText(c, { x:gx+j*cellW, y:gy-0.52, w:cellW, h:0.48, isTextBox:true,
    margin:0, align:"center", valign:"bottom", fontFace:BODY, fontSize:10, bold:true, color:INK }));
  rows.forEach((r,i) => {
    s.addText(r, { x:M, y:gy+i*cellH+0.16, w:1.85, h:0.34, isTextBox:true, margin:0, align:"right",
      fontFace:BODY, fontSize:10.5, color:INK });
    grid[i].forEach((v,j) => {
      s.addShape(p.ShapeType.rect, { x:gx+j*cellW+0.02, y:gy+i*cellH+0.02, w:cellW-0.06, h:cellH-0.06,
        fill:{ color: fills[v] }, line:{ color:WHITE, width:1.5 } });
      s.addText(words[v], { x:gx+j*cellW+0.02, y:gy+i*cellH+0.02, w:cellW-0.06, h:cellH-0.06,
        isTextBox:true, margin:0, align:"center", valign:"middle", fontFace:BODY, fontSize:9.5,
        bold:true, color: inks[v] });
    });
  });
  s.addText("how long a tool call takes", { x:M-0.05, y:gy+5*cellH+0.16, w:1.9, h:0.3, isTextBox:true,
    margin:0, align:"right", fontFace:BODY, fontSize:9.5, italic:true, color:MUTE });
  s.addText("link speed between the lab and the GPU", { x:gx, y:gy+5*cellH+0.16, w:5*cellW, h:0.3,
    isTextBox:true, margin:0, align:"center", fontFace:BODY, fontSize:9.5, italic:true, color:MUTE });
  card(s, 9.4, 2.46, 3.3, 3.3);
  s.addText("What this figure has to settle", { x:9.68, y:2.64, w:2.8, h:0.26, isTextBox:true,
    margin:0, fontFace:BODY, fontSize:11, bold:true, color:INK });
  s.addText([
    { text:"One grid per published strategy. If any of them has a red region, our claim holds. If they all merely fade to grey, it does not, and we say so.\n\n", options:{ color:MUTE } },
    { text:"The word in each cell matters as much as the colour — nobody should have to read this by hue alone.\n\n", options:{ color:MUTE } },
    { text:"A difference counts only if it exceeds 0.1 percentage points, because that is how closely our simulator tracks a real server.", options:{ color:INK, bold:true } },
  ], { x:9.68, y:2.96, w:2.8, h:2.7, isTextBox:true, margin:0, fontFace:BODY, fontSize:10.5,
       lineSpacingMultiple:1.14 });
  s.addText("Cell values above are placeholders showing the shape of the deliverable. The parameter sweep that fills them is running now: 540 combinations, three random seeds, two levels of how many agents run at once.",
    { x:M, y:6.35, w:W-2*M, h:0.5, isTextBox:true, margin:0, fontFace:BODY, fontSize:10.5,
      italic:true, color:RUST, lineSpacingMultiple:1.14 });
  s.addNotes("Be explicit in the meeting that the colours here are invented. What is real is the axes, the thresholds, and the decision rule.");
}

/* ========== 13. TARGET FIGURE TWO: cost breakdown + headroom ========== */
{ const s = lightSlide();
  title(s, "Target figure two: where the time actually goes, and how much is left to win",
           "Splits each strategy's cost into moving data versus reprocessing it, against an unreachable ideal", false, true);
  illustrativeTag(s);
  const labels = ["Simple rule\n(discard)","Simple rule\n(spill instead)","Offload during\nthe pause","Learn what\ncomes next","Our design\n(planned)","Perfect\nforesight"];
  s.addChart(p.ChartType.bar, [
    { name:"Time spent reprocessing", labels, values:[42, 18, 21, 19, 16, 11] },
    { name:"Time spent moving data", labels, values:[0, 46, 38, 31, 6, 0] },
  ], { x:M, y:2.08, w:7.8, h:3.95, ...AX,
       barDir:"col", barGrouping:"stacked", barGapWidthPct:50,
       showValue:true, dataLabelPosition:"ctr", dataLabelFormatCode:'0',
       dataLabelColor:WHITE,
       showLegend:true, legendPos:"b", legendFontFace:BODY, legendFontSize:11, legendColor:MUTE,
       valAxisTitle:"time to first token, 95th percentile (seconds)", showValAxisTitle:true,
       valAxisTitleFontSize:11, valAxisTitleColor:MUTE, valAxisTitleFontFace:BODY });
  card(s, 8.65, 1.98, 4.05, 3.8);
  s.addText("What it should show if we are right", { x:8.93, y:2.16, w:3.5, h:0.26, isTextBox:true,
    margin:0, fontFace:BODY, fontSize:11, bold:true, color:INK });
  s.addText([
    { text:"Strategies that spill the cache elsewhere spend most of their time moving data, and end up slower overall than simply discarding it.\n\n", options:{ color:MUTE } },
    { text:"The rightmost bar is an offline strategy that can see the future. It is not a competitor — it tells us how much room there is to improve at all.\n\n", options:{ color:MUTE } },
    { text:"If that gap is small, no policy can help much, and the project should change direction rather than optimise a solved problem.", options:{ color:INK, bold:true } },
  ], { x:8.93, y:2.48, w:3.5, h:3.1, isTextBox:true, margin:0, fontFace:BODY, fontSize:10.5,
       lineSpacingMultiple:1.14 });
  s.addText("Heights above are invented. The two-part split is the point: no published paper in this area reports how much of its cost is data movement, because in a datacenter that cost is negligible. In our setting it is the whole story.",
    { x:M, y:6.30, w:W-2*M, h:0.5, isTextBox:true, margin:0, fontFace:BODY, fontSize:10.5,
      italic:true, color:RUST, lineSpacingMultiple:1.14 });
  s.addNotes("The data-movement split is genuinely novel reporting. Lead with it in the writeup.");
}

/* ========== 14. SOLUTION DIRECTION ========== */
{ const s = lightSlide();
  title(s, "Where our own design is heading",
           "Four directions, each earned by something we measured rather than chosen up front");
  const dirs = [
    ["Treat discarding as a legitimate choice",
     "Every system we studied treats throwing the cache away as failure. On our measured link it is the cheapest correct action for a long stall. A strategy that is allowed to discard should beat one that must spill.",
     "from the nine-minutes-versus-fifteen-seconds measurement"],
    ["Price the network as part of the memory hierarchy",
     "Decide where a block goes knowing what the link costs, instead of treating remote memory as a free overflow bin. Including the decision not to move it at all.",
     "same measurement, opposite direction"],
    ["Use the protocol, not just recent history",
     "A lab agent's next step is often known in advance — it is written in the experimental protocol. That is stronger information than guessing from recent access patterns.",
     "from the lab agent we built"],
    ["Decide what to do when the link goes down",
     "No system we reviewed handles losing its connection. For a lab that must keep running, that is not an edge case.",
     "nobody has looked at this"],
  ];
  let y = 2.02;
  dirs.forEach((d,i) => {
    card(s, M, y, W-2*M, 1.12, i===3 ? "F2F4F5" : TINT);
    chip(s, M+0.26, y+0.34, i+1, i===3 ? MUTE : TEAL);
    s.addText(d[0], { x:M+0.9, y:y+0.13, w:6.5, h:0.3, isTextBox:true, margin:0, fontFace:BODY,
      fontSize:14.5, bold:true, color:INK });
    s.addText(d[1], { x:M+0.9, y:y+0.45, w:6.2, h:0.6, isTextBox:true, margin:0, fontFace:BODY,
      fontSize:11, color:MUTE, lineSpacingMultiple:1.1 });
    s.addText(d[2], { x:7.85, y:y+0.40, w:4.15, h:0.42, isTextBox:true, margin:0, fontFace:BODY,
      fontSize:10.5, italic:true, color: i===3 ? MUTE : "0A6A85" });
    y += 1.18;
  });
  s.addText("One caveat we have to face: all four of these are about eviction and placement. For the smallest devices that is the wrong problem — a single request does not fit, so the fix would have to be compressing the cache or splitting a request, not choosing what to discard. We have to say which hardware we are designing for.",
    { x:M, y:6.52, w:W-2*M, h:0.78, isTextBox:true, margin:0, fontFace:BODY, fontSize:11.5,
      bold:true, color:RUST, lineSpacingMultiple:1.12 });
  s.addNotes("That caveat is decision (b) in the meeting. We cannot both scope to feasible devices and take on a compression mechanism in the time left.");
}

/* ========== 15. WHAT WE MUST FIGURE OUT ========== */
{ const s = lightSlide();
  title(s, "What we still have to figure out to pursue any of that",
           "Ordered by what blocks what, not by effort");
  const q = [
    ["What does each published strategy actually assume?",
     "We are testing four systems against three assumptions, but we have not yet read each paper's evaluation setup closely enough to say which system depends on which. Without that we will observe a failure and be unable to say what caused it.",
     "blocks the conclusion", RUST],
    ["Can we rebuild a published strategy faithfully at all?",
     "Two of the four released no code, so we rebuild their policies from prose. None is rebuilt yet — which means the central claim, that one of them loses to the simple rule somewhere, cannot currently be tested. Start with the one whose source we can read, to check the method before applying it blind.",
     "blocks the whole claim", RUST],
    ["How long are a lab agent's contexts?",
     "The infeasibility finding depends entirely on context length. If lab agents carry shorter contexts than coding agents, small devices come back into play and the design direction changes.",
     "changes the target", TEAL],
    ["What counts as losing to the simple rule?",
     "Median latency, worst-case latency, or total cost? We know the threshold for cache hit rate because we measured our simulator against a real server. Latency needs its own, and a figure will decide it for us if we do not.",
     "blocks the headline figure", TEAL],
  ];
  let y = 2.04;
  q.forEach((r,i) => {
    card(s, M, y, W-2*M, 1.16);
    chip(s, M+0.26, y+0.36, i+1, r[3]);
    s.addText(r[0], { x:M+0.9, y:y+0.14, w:7.0, h:0.3, isTextBox:true, margin:0, fontFace:BODY,
      fontSize:14, bold:true, color:INK });
    s.addText(r[1], { x:M+0.9, y:y+0.46, w:7.0, h:0.64, isTextBox:true, margin:0, fontFace:BODY,
      fontSize:10.5, color:MUTE, lineSpacingMultiple:1.1 });
    s.addShape(p.ShapeType.roundRect, { x:8.55, y:y+0.38, w:2.0, h:0.34, rectRadius:0.08,
      fill:{ color: r[3]===RUST ? "FBE6E1" : "E7F3F6" }, line:{ color: r[3]===RUST ? "FBE6E1" : "E7F3F6", width:0 } });
    s.addText(r[2], { x:8.55, y:y+0.38, w:2.0, h:0.34, isTextBox:true, margin:0, align:"center",
      valign:"middle", fontFace:BODY, fontSize:9.5, bold:true, color: r[3]===RUST ? "9E3A20" : "0A6A85" });
    y += 1.28;
  });
  s.addNotes("Items one and two are the genuine blockers. Three and four change what we aim at rather than whether we can aim.");
}

/* ========== 16. BY NEXT WEDNESDAY ========== */
{ const s = darkSlide();
  title(s, "By next Wednesday, 7 October", "Five days before the decision point on whether this line of work holds", true);
  const items = [
    ["Rebuild the timer-based strategy and show it reproduces its own published number", "Dax"],
    ["Read the four papers' evaluation setups and record what each takes for granted", "Dax"],
    ["Bring back the parameter sweep results, and the server logs that let us check the simulator against a real one", "whoever drives the cluster"],
    ["Measure how long a lab agent's contexts actually get — this decides which hardware is even in play", "Malhar"],
    ["Agree what counts as losing to the simple rule, and which hardware we design for", "all of us, in the room"],
  ];
  let y = 1.95;
  items.forEach((it,i) => {
    s.addShape(p.ShapeType.roundRect, { x:M, y, w:W-2*M, h:0.78, rectRadius:0.06,
      fill:{color:TINTD}, line:{color:TINTD, width:0} });
    chip(s, M+0.26, y+0.18, i+1, i<3 ? "E8845F" : TEAL);
    s.addText(it[0], { x:M+0.9, y:y+0.19, w:8.1, h:0.42, isTextBox:true, margin:0, fontFace:BODY,
      fontSize:12.5, color:WHITE, lineSpacingMultiple:1.06 });
    s.addText(it[1], { x:9.4, y:y+0.24, w:2.9, h:0.32, isTextBox:true, margin:0, align:"right",
      fontFace:BODY, fontSize:12, bold:true, color:"7FB8C7" });
    y += 0.92;
  });
  s.addText("Why the first item moved up: not one published strategy is rebuilt yet, so the central claim — that one of them loses to the simple rule somewhere — cannot be tested at all today. The timer-based one goes first because it is the only one whose source we can read, so it checks our rebuilding method while there is still something to check it against.",
    { x:M, y:6.52, w:W-2*M, h:0.72, isTextBox:true, margin:0, fontFace:BODY, fontSize:11,
      italic:true, color:"A8C4CC", lineSpacingMultiple:1.12 });
  s.addNotes("Five days of slack before the decision point. The first three are the critical path: without a rebuilt published strategy there is no comparison to draw, and the sweep currently running can only compare our own baselines against each other. If any of the three slips we should decide on Wednesday to narrow scope rather than push the date. The lab workload's structural check has come off this list -- we are treating the trace as realistic on judgement, which means the writeup describes it as an agent we built rather than one validated against measured behaviour.");
}

p.writeFile({ fileName: "edgekv-context-deck.pptx" }).then(f => console.log("wrote", f));
