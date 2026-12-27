/*
  The gallery's covers: a line drawing and a set of colours for every voice.

  Each drawing is 96 loops. The loudness of the voice's cleaned recording sets
  their size, one loop per slice, from src/data/voice-peaks.json. The choice of
  curve and of colour is art direction and says nothing about the voice.
*/
import demo from '../../../docs/voices/demo.json';
import peaks from '../data/voice-peaks.json';

const { cos, sin, PI } = Math;
const ALPHABET = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_';

const languages = ['en', 'es', 'fr', 'de', 'it', 'pl', 'pt', 'nl', 'sv', 'da'];
const leading = ['joe', 'kathleen', 'lucy'];

/** The order of the gallery: Joe, Kathleen and Lucy, then by language and name. */
export const order = demo.voices
  .map((v) => ({ name: v.name, title: v.title, language: languages.indexOf(v.language_id), place: leading.includes(v.name) ? leading.indexOf(v.name) : leading.length }))
  .sort((a, b) => a.language - b.language || a.place - b.place || a.title.localeCompare(b.title))
  .map((v) => v.name);

// Light ground, line, dark ground. The line's dark-theme colour is derived below.
const colours = [
  ['#c5eafb', '#0056c8', '#183750'], ['#ffccaf', '#d2370a', '#502b20'], ['#d4eac5', '#00624f', '#1b3c34'], ['#e1d7fc', '#5a32aa', '#382f52'],
  ['#fbe3a0', '#ac5204', '#493820'], ['#c3e9e3', '#006386', '#133b46'], ['#ffcddd', '#c01b4b', '#492637'], ['#cbdafa', '#2539b6', '#242f53'],
];

/**
 * What `filter: invert(1) hue-rotate(180deg)` makes of a colour. The dark theme
 * puts that filter on the drawing, and the waveform has to match it.
 */
function lit(hex: string) {
  const [r, g, b] = [1, 3, 5].map((i) => 255 - parseInt(hex.slice(i, i + 2), 16));
  const rows = [[-0.574, 1.43, 0.144], [0.426, 0.43, 0.144], [0.426, 1.43, -0.856]];
  return '#' + rows.map(([x, y, z]) => Math.max(0, Math.min(255, Math.round(x * r + y * g + z * b))).toString(16).padStart(2, '0')).join('');
}

/** Sets of eight are shifted against each other, so curve and colour pair up differently in each. */
export function palette(name: string) {
  const index = order.indexOf(name);
  const [paper, ink, night] = colours[(index + Math.floor(index / colours.length) * 3) % colours.length];
  return { paper, ink, night, lit: lit(ink), unlit: lit(night) };
}

export function cover(name: string) {
  const index = order.indexOf(name);
  const energy = [...peaks[name as keyof typeof peaks].source.bars].map((c) => ALPHABET.indexOf(c) / 63);
  const phase = (energy.indexOf(1) / energy.length) * PI;
  const bounds = { left: Infinity, top: Infinity, right: -Infinity, bottom: -Infinity };
  // Averaged over about a second, so the surface stays continuous.
  const weights = [1, 3, 7, 13, 20, 27, 35, 40, 44, 40, 35, 27, 20, 13, 7, 3, 1];
  const total = weights.reduce((a, b) => a + b);
  const tilt = (Math.floor(index / 8) - 0.5) * 0.41;
  const round = (n: number) => Math.round(n * 10) / 10;

  const loops = energy.map((_, i) => {
    const volume = weights.reduce((sum, w, j) => sum + w * energy[(i + j + energy.length - 8) % energy.length], 0) / total;
    const t = (i * 2 * PI) / energy.length;
    const a = t + phase;
    const r = 0.68 + volume * 1.12;
    // Centre, radii and turn of loop i, for eight different curves.
    const [cx, cy, rx, ry, turn] = [
      [70 * cos(t), 33 * sin(t) + 22 * sin(2 * t + phase), 42 * r, 53 * r, t],
      [50 * sin(t), 25 * cos(t), 70 * r, 23 * r, 0.6 + sin(t + 1.5)],
      [83 * cos(t), 34 * sin(2 * t), 30 * r, 49 * r, sin(t) * 0.6],
      [60 * cos(t), 55 * sin(t), (40 + 16 * sin(5 * a)) * r, 19 * r, t + 0.7],
      [60 * cos(t), 50 * sin(t), (48 + 20 * sin(3 * a)) * r, 24 * r, t - 0.3],
      [48 * sin(t), 35 * cos(t), 88 * r, 26 * r, sin(a)],
      [60 * cos(t), 32 * sin(t), 51 * r, 47 * r, 3 * a],
      [45 * cos(t), 38 * sin(2 * t), 50 * r, 41 * r, t],
    ][index % 8];
    const x = cx * cos(tilt) - cy * sin(tilt);
    const y = cx * sin(tilt) + cy * cos(tilt);
    const angle = turn + tilt;
    const w = Math.hypot(rx * cos(angle), ry * sin(angle));
    const h = Math.hypot(rx * sin(angle), ry * cos(angle));
    bounds.left = Math.min(bounds.left, x - w);
    bounds.right = Math.max(bounds.right, x + w);
    bounds.top = Math.min(bounds.top, y - h);
    bounds.bottom = Math.max(bounds.bottom, y + h);
    return `<ellipse rx="${round(rx)}" ry="${round(ry)}" transform="translate(${round(x)} ${round(y)})rotate(${Math.round((angle * 180) / PI) % 360})"/>`;
  });
  const { left, right, top, bottom } = bounds;
  const fit = `scale(${(200 / (right - left)).toFixed(3)} ${(138 / (bottom - top)).toFixed(3)})translate(${round(-(left + right) / 2)} ${round(-(top + bottom) / 2)})`;
  return `<svg xmlns="http://www.w3.org/2000/svg" width="408" height="284" viewBox="-102 -71 204 142"><g fill="none" stroke="${palette(name).ink}" stroke-width=".76" transform="${fit}">${loops.join('')}</g></svg>`;
}
