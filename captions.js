// Two-way captions: what the other people in the meeting say, as live text.
// Uses the browser's built-in speech recognition (Chrome and Edge). In Chrome the audio
// is sent to Google's speech service to be turned into text, so it needs internet.
// It listens through the microphone, so use speakers (not headphones) to let it hear
// the meeting. It pauses while our own voice is speaking, so it doesn't caption itself.

export class Captions {
  constructor({ onFinal, onInterim, onState }) {
    this.SR = window.SpeechRecognition || window.webkitSpeechRecognition;
    this.supported = !!this.SR;
    this.onFinal = onFinal;
    this.onInterim = onInterim;
    this.onState = onState;
    this.wanted = false;
    this.paused = false;
    this.running = false;
    this.lang = "en-US";
  }

  start(lang = this.lang) {
    if (!this.supported) { this.onState("not-supported"); return; }
    this.lang = lang;
    this.wanted = true;
    this.paused = false;
    this.launch();
  }

  launch() {
    if (this.running || !this.wanted || this.paused) return;
    const rec = new this.SR();
    rec.lang = this.lang;
    rec.continuous = true;
    rec.interimResults = true;
    rec.onstart = () => { this.running = true; this.onState("listening"); };
    rec.onresult = (e) => {
      let interim = "";
      for (let i = e.resultIndex; i < e.results.length; i++) {
        const r = e.results[i];
        if (r.isFinal) { const t = r[0].transcript.trim(); if (t) this.onFinal(t); }
        else interim += r[0].transcript;
      }
      this.onInterim(interim.trim());
    };
    rec.onerror = (e) => {
      if (e.error === "not-allowed" || e.error === "service-not-allowed") { this.wanted = false; this.onState("no-mic"); }
      else if (e.error === "network") this.onState("network");
    };
    rec.onend = () => {
      this.running = false;
      this.onInterim("");
      if (this.wanted && !this.paused) setTimeout(() => this.launch(), 300);   // Chrome stops after silence
      else if (!this.wanted) this.onState("off");
    };
    this.rec = rec;
    try { rec.start(); } catch (e) { this.running = false; }
  }

  stop() {
    this.wanted = false;
    if (this.rec) this.rec.stop();
    this.onState("off");
  }

  pause() {
    if (!this.wanted) return;
    this.paused = true;
    if (this.rec) this.rec.stop();
  }

  resume() {
    if (!this.wanted || !this.paused) return;
    this.paused = false;
    this.launch();
  }
}
