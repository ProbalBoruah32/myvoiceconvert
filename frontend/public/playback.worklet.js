class PlaybackProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.queue = [];
    this.samples = new Float32Array(0);
    this.port.onmessage = (event) => {
      const next = new Float32Array(event.data);
      const merged = new Float32Array(this.samples.length + next.length);
      merged.set(this.samples);
      merged.set(next, this.samples.length);
      if (merged.length > 480000) this.queue.length = 0;
      this.samples = merged;
    };
  }
  process(_inputs, outputs) {
    const output = outputs[0][0];
    if (this.samples.length >= output.length) {
      output.set(this.samples.subarray(0, output.length));
      this.samples = this.samples.slice(output.length);
    } else {
      const available = this.samples.length;
      if (available) output.set(this.samples);
      this.samples = new Float32Array(0);
    }
    return true;
  }
}
registerProcessor("playback-processor", PlaybackProcessor);
