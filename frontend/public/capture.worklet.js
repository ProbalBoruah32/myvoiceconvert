class CaptureProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.acc = [];
    this.ratio = sampleRate / 16000;
    this.phase = 0;
  }
  process(inputs) {
    const input = inputs[0]?.[0];
    if (!input) return true;
    for (let i = 0; i < input.length; i++) {
      this.phase += 1;
      if (this.phase >= this.ratio) {
        this.phase -= this.ratio;
        this.acc.push(input[i]);
      }
    }
    if (this.acc.length >= 1600) {
      const chunk = new Float32Array(this.acc.slice(0, 1600));
      this.acc.splice(0, 1600);
      this.port.postMessage(chunk.buffer, [chunk.buffer]);
    }
    return true;
  }
}
registerProcessor("capture-processor", CaptureProcessor);
