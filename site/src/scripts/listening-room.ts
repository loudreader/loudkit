/*
  The voice gallery's player.

  The state is a voice and a length. Stepping changes the voice and keeps the
  length, and every step starts at the beginning, so two voices are always
  compared on the same words. The player wears the colours and the drawing of the
  selected voice's cover. There is one `Audio` element and it is given an
  address only when somebody presses play: nothing is fetched before that.

  The waveforms are measured from the recordings (scripts/build-voice-peaks.mjs)
  and the played part follows the element's own `currentTime`.
*/
type Length = 'short' | 'mid' | 'long';
interface Recording { src: string; seconds: number; bars: string }
interface Voice {
  name: string; title: string; language: string; languageId: string;
  presentation: string; timbre: string;
  samples: Record<Length, Recording>; reference: Recording;
  profile: string; use: string;
  cover: string; paper: string; ink: string; night: string; lit: string;
  source: { name: string; url: string; license: string };
}

const ALPHABET = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_';
const clock = (s: number) => `${Math.floor(s / 60)}:${String(Math.round(s) % 60).padStart(2, '0')}`;

/** One vertical stroke per slice of the recording, centred. */
function wavePath(bars: string, every = 1) {
  if (!bars) return 'M0 50H96';
  let d = '';
  for (let i = 0; i < bars.length; i += every) {
    let level = 0;
    for (let n = i; n < i + every; n++) level = Math.max(level, ALPHABET.indexOf(bars[n]) / 63);
    const half = 1 + level * 45;
    d += `M${i / every + 0.5} ${(50 - half).toFixed(1)}V${(50 + half).toFixed(1)}`;
  }
  return d;
}

function start(room: HTMLElement) {
  const one = <T extends Element = HTMLElement>(selector: string) => room.querySelector<T>(selector)!;
  const all = <T extends Element = HTMLElement>(selector: string) => [...room.querySelectorAll<T>(selector)];
  const { voices, texts } = JSON.parse(one('[data-voices]').textContent!) as { voices: Voice[]; texts: Record<string, Record<Length, string>> };
  const byName = new Map(voices.map((v) => [v.name, v]));
  const rows = all<HTMLButtonElement>('.lk-row');
  const player = one('[data-player]');
  const drawing = one<HTMLImageElement>('[data-drawing]');
  const open = one<HTMLButtonElement>('[data-open]');
  const narrow = matchMedia('(max-width: 59.99rem)');
  const seek = one<HTMLInputElement>('[data-seek]');
  const search = one<HTMLInputElement>('[data-search-input]');
  const status = one('[data-status]');
  const copy = one<HTMLButtonElement>('[data-copy]');
  const calm = matchMedia('(prefers-reduced-motion: reduce)');

  const audio = new Audio();
  audio.preload = 'none';
  let voice = voices[0];
  let length: Length = 'short';
  let reference = false; // the cleaned recording is on, instead of a text
  let language = 'all';
  let presentation = 'all';
  let playing = false;
  let startAt = 0; // seconds, chosen on the waveform before anything is loaded
  let request = 0;
  let loadingTimer = 0;

  const recording = () => (reference ? voice.reference : voice.samples[length]);
  const loaded = () => audio.getAttribute('src') === recording().src;
  const duration = () => (loaded() && Number.isFinite(audio.duration) ? audio.duration : recording().seconds);
  const position = () => (loaded() && audio.readyState > 0 ? audio.currentTime : startAt);
  const rowOf = (v: Voice) => rows.find((r) => r.dataset.voice === v.name)!;
  const visible = () => rows.filter((r) => !r.closest<HTMLElement>('li')!.hidden && !r.closest<HTMLElement>('section')!.hidden);

  function drawProgress() {
    const total = duration();
    const at = Math.min(position(), total);
    player.style.setProperty('--played', String(total ? at / total : 0));
    player.classList.toggle('is-under-way', playing || at > 0);
    seek.value = String(Math.round((at / total) * 1000) || 0);
    seek.setAttribute('aria-valuetext', `${clock(at)} of ${clock(total)}`);
    one('[data-elapsed]').textContent = clock(Math.floor(at));
    one('[data-duration]').textContent = clock(total);
  }

  function drawPlaying() {
    room.classList.toggle('is-playing', playing);
    all('[data-play]').forEach((b) => b.setAttribute('aria-label', `${playing ? 'Pause' : 'Play'} ${voice.title}`));
    rows.forEach((row) => {
      const on = playing && !reference && row.dataset.voice === voice.name;
      row.classList.toggle('is-playing', on);
      const { title, samples } = byName.get(row.dataset.voice!)!;
      row.setAttribute('aria-label', `${on ? 'Pause' : 'Play'} ${title}, ${row.querySelector('.lk-row-timbre')!.textContent!.toLowerCase()}, ${row.querySelector('.lk-row-kind')!.textContent}, ${clock(samples[length].seconds)}`);
    });
    const button = one('[data-reference]');
    button.textContent = playing && reference ? 'Pause the cleaned recording' : 'Hear the cleaned recording';
    button.setAttribute('aria-pressed', String(reference));
  }

  function drawVoice() {
    one('[data-name]').textContent = voice.title;
    open.setAttribute('aria-label', `Open player, ${voice.title}`);
    wearCover();
    one('[data-meta]').textContent = `${voice.timbre}. ${voice.language}, ${voice.presentation}.`;
    const path = wavePath(recording().bars);
    all('.lk-stage-wave path').forEach((p) => p.setAttribute('d', path));

    const text = one('[data-text]');
    text.textContent = reference ? `The cleaned recording behind ${voice.title}.` : texts[voice.languageId][length];
    text.lang = reference ? 'en' : voice.languageId;
    text.dataset.size = reference ? 'short' : length;
    all('[data-length]').forEach((b) => {
      b.setAttribute('aria-pressed', String(!reference && b.dataset.length === length));
      b.title = clock(voice.samples[b.dataset.length as Length].seconds);
    });

    one('[data-use]').textContent = voice.use;
    copy.textContent = 'Copy';
    const profile = one<HTMLAnchorElement>('[data-profile]');
    profile.href = voice.profile;
    profile.textContent = `Download ${voice.title} profile`;
    const source = one<HTMLAnchorElement>('[data-source]');
    source.href = voice.source.url;
    source.textContent = voice.source.name;
    one('[data-licence]').textContent = voice.source.license;

    const shown = visible();
    rows.forEach((row) => {
      const on = row.dataset.voice === voice.name;
      if (on) row.setAttribute('aria-current', 'true'); else row.removeAttribute('aria-current');
      row.tabIndex = -1;
    });
    // One tab stop for the whole list: the selected voice, or the first one shown.
    const stop = shown.find((r) => r.dataset.voice === voice.name) ?? shown[0];
    if (stop) stop.tabIndex = 0;
    const at = shown.findIndex((r) => r.dataset.voice === voice.name);
    for (const button of all<HTMLButtonElement>('[data-step]')) {
      const next = neighbour(Number(button.dataset.step), shown, at);
      button.disabled = !next;
      button.setAttribute('aria-label', `${button.dataset.step === '1' ? 'Next' : 'Previous'} voice${next ? `, ${byName.get(next.dataset.voice!)!.title}` : ''}`);
    }
    drawPlaying();
    drawProgress();
  }

  /** The voice's colours cross over in the stylesheet; its drawing fades in once it is there. */
  function wearCover() {
    if (drawing.getAttribute('src') === voice.cover) return;
    for (const colour of ['paper', 'ink', 'night', 'lit'] as const) player.style.setProperty(`--${colour}`, voice[colour]);
    drawing.src = voice.cover;
    if (calm.matches) return;
    const mine = voice;
    drawing.style.opacity = '0';
    const show = () => {
      if (mine !== voice) return;
      drawing.style.opacity = '';
      drawing.animate([{ opacity: 0 }, { opacity: 1 }], { duration: 260, easing: 'ease-out' });
    };
    drawing.decode().then(show, show);
  }

  /** The rows' own outlines, on one time scale: a longer shape is a slower reading. */
  function drawRows() {
    const longest = Math.max(...voices.map((v) => v.samples[length].seconds));
    rows.forEach((row) => {
      const sample = byName.get(row.dataset.voice!)!.samples[length];
      const svg = row.querySelector('svg')!;
      svg.style.width = `${(sample.seconds / longest) * 100}%`;
      svg.firstElementChild!.setAttribute('d', wavePath(sample.bars, 2));
      row.querySelector('[data-row-time]')!.textContent = clock(sample.seconds);
    });
  }

  function neighbour(by: number, shown = visible(), at = shown.findIndex((r) => r.dataset.voice === voice.name)) {
    if (!shown.length || (shown.length === 1 && at === 0)) return undefined;
    if (at < 0) return by > 0 ? shown[0] : shown[shown.length - 1];
    return shown[(at + by + shown.length) % shown.length];
  }

  function settle() {
    playing = false;
    clearTimeout(loadingTimer);
    if (status.textContent === 'Loading') status.textContent = '';
    drawPlaying();
    drawProgress();
  }

  /** Lets go of the current recording, so the next play starts at its beginning. */
  function release() {
    request++;
    audio.pause();
    audio.removeAttribute('src');
    startAt = 0;
    status.textContent = '';
    settle();
  }

  function play() {
    const mine = ++request;
    if (!loaded()) {
      audio.src = recording().src;
      if (startAt) audio.currentTime = startAt;
    }
    playing = true;
    status.textContent = '';
    expectSound();
    drawPlaying();
    tick();
    audio.play().catch(() => {
      // Switching voices aborts the previous play promise; it must not stop the new one.
      if (mine !== request) return;
      release();
      status.textContent = 'Could not load. Check your connection, then press play.';
    });
  }

  /** Says so when sound takes long enough to be missed. */
  function expectSound() {
    clearTimeout(loadingTimer);
    loadingTimer = window.setTimeout(() => { if (playing && audio.readyState < 3) status.textContent = 'Loading'; }, 400);
  }

  function pause() {
    request++;
    audio.pause();
    settle();
  }

  function tick() {
    if (!playing) return;
    drawProgress();
    if (!calm.matches) requestAnimationFrame(tick);
  }

  function choose(next: Voice, options: { play: boolean; reveal?: boolean }) {
    release();
    voice = next;
    reference = false;
    drawVoice();
    if (options.reveal) reveal();
    if (options.play) play();
  }

  function step(by: number, focusRow: boolean) {
    const next = neighbour(by);
    if (!next) return;
    choose(byName.get(next.dataset.voice!)!, { play: true, reveal: true });
    if (focusRow) rowOf(voice).focus({ preventScroll: true });
  }

  function reveal() {
    if (!player.classList.contains('is-open')) rowOf(voice).scrollIntoView({ block: 'nearest' });
  }

  // On a narrow screen the full player covers the page, so the page behind it is out of reach.
  let shut: HTMLElement[] = [];
  function setOpen(on: boolean) {
    if (on === player.classList.contains('is-open')) return;
    player.classList.toggle('is-open', on);
    open.setAttribute('aria-expanded', String(on));
    document.documentElement.style.overflow = on ? 'hidden' : '';
    if (on) {
      player.setAttribute('role', 'dialog');
      player.setAttribute('aria-modal', 'true');
      // Everything beside the player's own ancestors, except the site's cookie settings.
      const close = (parent: Element) => {
        for (const child of parent.children) {
          if (!(child instanceof HTMLElement) || child === player || child.inert || child.matches('[data-analytics-settings], [data-analytics-banner]')) continue;
          if (child.contains(player) || child.querySelector('[data-analytics-settings]')) close(child);
          else { child.inert = true; shut.push(child); }
        }
      };
      close(document.body);
      player.scrollTop = 0;
      one('[data-close]').focus();
    } else {
      player.removeAttribute('role');
      player.removeAttribute('aria-modal');
      shut.forEach((e) => { e.inert = false; });
      shut = [];
      reveal();
      if (narrow.matches) open.focus({ preventScroll: true });
    }
  }
  narrow.addEventListener('change', () => setOpen(false));

  function filter(reselect: boolean) {
    const query = search.value.trim().toLowerCase();
    const wanted = query ? 'all' : language; // a search looks through every language
    all('[data-filter]').forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.filter === wanted)));
    all('[data-presentation-filter]').forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.presentationFilter === presentation)));
    let count = 0;
    all('[data-group]').forEach((group) => {
      let inGroup = 0;
      group.querySelectorAll<HTMLElement>('.lk-row').forEach((row) => {
        const show = (wanted === 'all' || row.dataset.lang === wanted) && (presentation === 'all' || row.dataset.presentation === presentation) && row.dataset.search!.includes(query);
        row.closest('li')!.hidden = !show;
        if (show) inGroup++;
      });
      group.hidden = !inGroup;
      group.querySelector<HTMLElement>('[data-group-name]')!.hidden = wanted !== 'all';
      count += inGroup;
    });
    one('[data-count]').textContent = `${count} ${count === 1 ? 'voice' : 'voices'}`;
    one('[data-empty]').hidden = count > 0;
    const shown = visible();
    if (reselect && shown.length && !shown.some((r) => r.dataset.voice === voice.name)) choose(byName.get(shown[0].dataset.voice!)!, { play: false });
    else drawVoice();
  }

  audio.addEventListener('playing', () => { clearTimeout(loadingTimer); status.textContent = ''; });
  audio.addEventListener('waiting', expectSound);
  audio.addEventListener('timeupdate', drawProgress);
  audio.addEventListener('loadedmetadata', drawProgress);
  audio.addEventListener('ended', () => { audio.currentTime = 0; startAt = 0; settle(); });
  // A pause that did not come from the page: a headset button, a phone call.
  audio.addEventListener('pause', () => { if (playing && loaded() && !audio.ended) settle(); });
  audio.addEventListener('play', () => { if (!playing && loaded()) { playing = true; drawPlaying(); tick(); } });

  seek.addEventListener('input', () => {
    const at = (Number(seek.value) / 1000) * duration();
    if (loaded()) audio.currentTime = at; else startAt = at;
    drawProgress();
  });
  // Pressing the waveform plays from there; arrow keys on it only move the position.
  seek.addEventListener('pointerup', () => setTimeout(() => { if (!playing) play(); }));

  room.addEventListener('click', async (event) => {
    const button = (event.target as Element).closest<HTMLButtonElement>('button');
    if (!button) return;
    // Safari does not focus a pressed button, and the arrow keys need the focus here.
    button.focus({ preventScroll: true });
    const set = button.dataset;
    if (button.classList.contains('lk-row')) {
      if (button.classList.contains('is-playing')) pause();
      else choose(byName.get(set.voice!)!, { play: true });
    } else if ('play' in set) {
      if (playing) pause(); else play();
    } else if (set.step) {
      step(Number(set.step), false);
    } else if (set.length) {
      const wasPlaying = playing;
      const changed = reference || set.length !== length;
      length = set.length as Length;
      if (!changed) return;
      release();
      reference = false;
      drawRows();
      drawVoice();
      if (wasPlaying) play();
    } else if ('reference' in set) {
      if (reference && playing) { pause(); return; }
      if (!reference) { release(); reference = true; drawVoice(); }
      play();
    } else if ('open' in set) {
      setOpen(true);
    } else if ('close' in set) {
      setOpen(false);
    } else if (set.show) {
      room.dataset.view = set.show;
      all('[data-show]').forEach((b) => b.setAttribute('aria-pressed', String(b === button)));
      if (scrollY > 200) reveal();
    } else if (set.filter) {
      language = set.filter;
      search.value = '';
      filter(true);
    } else if (set.presentationFilter) {
      presentation = set.presentationFilter;
      filter(true);
    } else if ('copy' in set) {
      try { await navigator.clipboard.writeText(voice.use); button.textContent = 'Copied'; }
      catch { getSelection()?.selectAllChildren(one('[data-use]')); button.textContent = 'Selected, now copy'; }
    }
  });

  room.addEventListener('keydown', (event) => {
    if (event.altKey || event.ctrlKey || event.metaKey || event.shiftKey) return;
    const target = event.target as Element;
    if (target === search) {
      const hit = visible()[0];
      if (event.key === 'Enter' && search.value.trim() && hit) { event.preventDefault(); choose(byName.get(hit.dataset.voice!)!, { play: true }); }
      return;
    }
    if (event.key === 'Escape') { setOpen(false); return; }
    const by = { ArrowDown: 1, ArrowRight: 1, ArrowUp: -1, ArrowLeft: -1 }[event.key];
    if (!by) return;
    const inList = target.matches('.lk-row');
    if (target === seek || !(inList || target.closest('.lk-stage button, [data-reference]'))) return;
    event.preventDefault();
    step(by, inList);
  });
  search.addEventListener('input', () => filter(false));

  // A long text scrolls inside the player, so it must be reachable from the keyboard.
  const text = one('[data-text]');
  const fit = () => {
    const more = text.scrollHeight > text.clientHeight + 1;
    text.classList.toggle('is-long', more);
    if (more) text.tabIndex = 0; else text.removeAttribute('tabindex');
  };
  new ResizeObserver(fit).observe(text);
  new MutationObserver(() => { text.scrollTop = 0; fit(); }).observe(text, { childList: true });

  drawRows();
  drawVoice();
}

document.querySelectorAll<HTMLElement>('[data-room]').forEach(start);
