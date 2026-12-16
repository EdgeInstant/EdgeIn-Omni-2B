class MicrophoneFrames extends AudioWorkletProcessor {
  constructor({processorOptions}) {
    super();
    const {frameSamples, inputRate} = processorOptions;
    this.frameSamples = frameSamples;
    this.inputRate = inputRate;
    this.samples = new Int16Array(frameSamples);
    this.size = 0;
    this.phase = 0;
    this.sum = 0;
    this.count = 0;
    this.energy = 0;
  }
  process(inputs) {
    const input = inputs[0]?.[0];
    if (!input) return true;
    for (const sample of input) {
      this.sum += sample;
      this.count += 1;
      this.phase += this.inputRate;
      if (this.phase < sampleRate) continue;
      this.phase -= sampleRate;
      const mean = this.sum / this.count;
      this.sum = this.count = 0;
      this.energy += mean * mean;
      this.samples[this.size++] = Math.max(-32768, Math.min(32767, Math.round(mean * 32768)));
      if (this.size === this.frameSamples) {
        const pcm = this.samples.buffer;
        this.port.postMessage({pcm, rms: Math.sqrt(this.energy / this.frameSamples)}, [pcm]);
        this.samples = new Int16Array(this.frameSamples);
        this.size = this.energy = 0;
      }
    }
    return true;
  }
}
registerProcessor("edgeinstant-mic", MicrophoneFrames);
