/*
  Measures the loudness outline of every gallery recording, once, by hand.

    node site/scripts/build-voice-peaks.mjs <folder that holds the demo Space's audio/>

  The gallery draws these outlines before anything is downloaded, so a visitor
  sees the real shape of a recording without the page fetching 192 files. The
  result is committed as src/data/voice-peaks.json. Every entry carries the
  start of its recording's SHA-256: the page drops an outline whose recording
  has changed since, rather than drawing the wrong one. Needs ffmpeg.
*/
import { execFileSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { readFileSync, writeFileSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const SITE = path.dirname(path.dirname(fileURLToPath(import.meta.url)));
const VOICES = path.join(path.dirname(SITE), 'docs/voices');
const demoFolder = process.argv[2];
if (!demoFolder) throw new Error('Pass the folder that holds the demo Space’s audio/ directory.');

const BARS = 96;
const RATE = 16000;
const ALPHABET = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_';
const sha = (file) => createHash('sha256').update(readFileSync(file)).digest('hex');

function outline(file) {
  const raw = execFileSync('ffmpeg', ['-v', 'error', '-i', file, '-ac', '1', '-ar', String(RATE), '-f', 'f32le', '-'], { maxBuffer: 1 << 28 });
  const samples = new Float32Array(raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.byteLength));
  // Root mean square per slice: closer to what is heard than the single highest sample.
  const levels = Array.from({ length: BARS }, (_, i) => {
    const from = Math.floor((i * samples.length) / BARS);
    const to = Math.floor(((i + 1) * samples.length) / BARS);
    let sum = 0;
    for (let n = from; n < to; n++) sum += samples[n] ** 2;
    return Math.sqrt(sum / Math.max(1, to - from));
  });
  const top = Math.max(...levels);
  return { bars: levels.map((l) => ALPHABET[Math.round((l / top) * 63)]).join(''), seconds: samples.length / RATE };
}

const demo = JSON.parse(readFileSync(path.join(VOICES, 'demo.json'), 'utf8'));
const roster = JSON.parse(readFileSync(path.join(VOICES, 'roster/provenance.json'), 'utf8'));
const out = {};
for (const voice of demo.voices) {
  const entry = (out[voice.name] = {});
  for (const [length, sample] of Object.entries(voice.samples)) {
    const file = path.join(demoFolder, sample.audio);
    if (sha(file) !== sample.sha256) throw new Error(`${file} is not the recording demo.json describes`);
    entry[length] = { sha: sample.sha256.slice(0, 12), bars: outline(file).bars };
  }
  const source = path.join(VOICES, 'roster', roster.find((v) => v.name === voice.name).reference.public_preview);
  const measured = outline(source);
  entry.source = { sha: sha(source).slice(0, 12), bars: measured.bars, seconds: Number(measured.seconds.toFixed(2)) };
}
writeFileSync(path.join(SITE, 'src/data/voice-peaks.json'), JSON.stringify(out, null, 1) + '\n');
console.log(`${Object.keys(out).length} voices written`);
