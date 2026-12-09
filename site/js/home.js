// Home page: scroll reveals, footage that plays only when on screen, gentle
// parallax, and the numbers refreshed from data/index.json (the same file the
// leaderboard page reads). The HTML already holds every number and every word,
// so the page reads the same without JavaScript or if the data fails to load.
import { fetchJSON } from './data.js';

const motionQuery = window.matchMedia('(prefers-reduced-motion: reduce)');
let reduced = motionQuery.matches;
let userPaused = false;

// ------------------------------------------------------------------ nav
const nav = document.querySelector('.site-nav--overlay');
function updateNav() {
  if (nav) nav.classList.toggle('is-solid', window.scrollY > window.innerHeight * 0.6);
}

// --------------------------------------------------------------- reveals
const reveals = document.querySelectorAll('.reveal');
if ('IntersectionObserver' in window) {
  const io = new IntersectionObserver((entries) => {
    for (const e of entries) {
      if (e.isIntersecting) { e.target.classList.add('is-in'); io.unobserve(e.target); }
    }
  }, { rootMargin: '0px 0px -8% 0px', threshold: 0.12 });
  reveals.forEach((el) => io.observe(el));
} else {
  reveals.forEach((el) => el.classList.add('is-in'));
}

// --------------------------------------------------------------- footage
// A clip plays only while its scene is on screen, never with reduced motion,
// and never after the visitor pressed "Pause footage".
const clips = [...document.querySelectorAll('[data-footage]')].map((box) => ({
  box, video: box.querySelector('video'), visible: false,
}));

function sync(clip) {
  const v = clip.video;
  if (!v) return;
  const want = clip.visible && !reduced && !userPaused && !document.hidden;
  if (want && v.paused) {
    if (v.preload === 'none') v.preload = 'auto';
    const p = v.play();
    if (p && p.catch) p.catch(() => { /* autoplay refused: the poster stays */ });
  } else if (!want && !v.paused) {
    v.pause();
  }
}
const syncAll = () => clips.forEach(sync);

if ('IntersectionObserver' in window) {
  const vio = new IntersectionObserver((entries) => {
    for (const e of entries) {
      const clip = clips.find((c) => c.box === e.target);
      if (clip) { clip.visible = e.isIntersecting; sync(clip); }
    }
  }, { threshold: 0.2 });
  clips.forEach((c) => vio.observe(c.box));
}
document.addEventListener('visibilitychange', syncAll);

const toggles = document.querySelectorAll('.motion-toggle');
function updateToggle() {
  toggles.forEach((b) => {
    b.hidden = reduced;
    b.setAttribute('aria-pressed', String(userPaused));
    b.textContent = userPaused ? 'Play footage' : 'Pause footage';
  });
}
toggles.forEach((b) => b.addEventListener('click', () => { userPaused = !userPaused; updateToggle(); syncAll(); }));
motionQuery.addEventListener?.('change', (e) => { reduced = e.matches; updateToggle(); syncAll(); frame(); });
updateToggle();

// --------------------------------------------------------------- parallax
// The pinned scene footage drifts a few percent while its scene scrolls by;
// the stroboscopic band drifts slower than the page. Transforms only.
const layers = [
  ...[...document.querySelectorAll('[data-parallax] video')].map((el) => ({ el, host: el.closest('.scene'), amount: 5, scale: 1.12 })),
  ...[...document.querySelectorAll('[data-parallax-soft] img')].map((el) => ({ el, host: el.parentElement, amount: 9, scale: 1 })),
];
let ticking = false;
function frame() {
  ticking = false;
  updateNav();
  const vh = window.innerHeight;
  for (const { el, host, amount, scale } of layers) {
    if (reduced) { el.style.transform = ''; continue; }
    const r = host.getBoundingClientRect();
    if (r.bottom < -vh || r.top > 2 * vh) continue;
    // -1 when the host enters at the bottom, +1 when it leaves at the top
    const p = Math.max(-1, Math.min(1, ((vh - r.top) / (vh + r.height)) * 2 - 1));
    el.style.transform = `translate3d(0, ${(-p * amount).toFixed(2)}%, 0) scale(${scale})`;
  }
}
function onScroll() {
  if (!ticking) { ticking = true; requestAnimationFrame(frame); }
}
window.addEventListener('scroll', onScroll, { passive: true });
window.addEventListener('resize', onScroll);
frame();

// ------------------------------------------------------------------- data
const WORDS = ['zero', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine', 'ten'];
const ordinal = (n) => {
  const s = n % 100 >= 11 && n % 100 <= 13 ? 'th' : ({ 1: 'st', 2: 'nd', 3: 'rd' }[n % 10] || 'th');
  return `${n}${s}`;
};
const trim = (x) => String(Number(x));          // 400.0 -> "400", 0.544 -> "0.544"
// The efficiency score is an effective glide ratio: no unit shown.
const unitOf = (c) => (c.name === 'efficiency' ? '' : ` ${c.unit}`);
const capitalise = (s) => s.charAt(0).toUpperCase() + s.slice(1);

function setText(el, text) { if (el && el.textContent !== text) el.textContent = text; }

function applyData(idx) {
  const models = Object.keys(idx.models);
  const challenges = Object.keys(idx.challenges);
  const counts = { models: models.length, challenges: challenges.length, gust_seeds: (idx.gust_seeds || []).length };

  document.querySelectorAll('[data-count]').forEach((el) => {
    const n = counts[el.dataset.count];
    if (n === undefined) return;
    // spelled out in running text, digits in the figures
    const word = /^[a-z]/i.test(el.textContent.trim());
    let t = word ? (WORDS[n] || String(n)) : String(n);
    if (word && /^[A-Z]/.test(el.textContent.trim())) t = capitalise(t);
    setText(el, t);
  });

  const anyModel = idx.models[models[0]];
  const perKg = anyModel?.fairness?.power_limit_W?.per_kg;
  if (perKg !== undefined) document.querySelectorAll('[data-fact="power_per_kg"]').forEach((el) => setText(el, trim(perKg)));

  document.querySelectorAll('[data-model][data-field]').forEach((el) => {
    const v = idx.models[el.dataset.model]?.[el.dataset.field];
    if (v !== undefined && v !== null) setText(el, trim(v));
  });

  // standings of every model in every challenge
  document.querySelectorAll('[data-standings]').forEach((box) => {
    const model = box.dataset.standings;
    box.querySelectorAll('li[data-challenge]').forEach((li) => {
      const c = idx.challenges[li.dataset.challenge];
      const row = (idx.leaderboard[li.dataset.challenge] || []).find((r) => r.model === model);
      if (!c || !row) return;
      setText(li.querySelector('.st-c'), c.title);
      setText(li.querySelector('.st-r'), row.rank ? ordinal(row.rank) : 'unranked');
      setText(li.querySelector('.st-s'), row.score_text ? `${row.score_text}${unitOf(c)}` : '');
      li.classList.toggle('is-first', row.rank === 1);
    });
  });

  // the current leader of each challenge
  document.querySelectorAll('[data-trial]').forEach((el) => {
    const name = el.dataset.trial;
    const c = idx.challenges[name];
    const lead = (idx.leaderboard[name] || []).find((r) => r.rank === 1);
    if (!c) return;
    setText(el.querySelector('.trial__name'), c.title);
    if (c.question) setText(el.querySelector('.trial__q'), c.question);
    if (c.measures) setText(el.querySelector('.trial__m'), c.measures);
    if (lead) {
      setText(el.querySelector('.trial__lead-model'), lead.model);
      setText(el.querySelector('.trial__lead-score'), `${lead.score_text}${unitOf(c)}`);
    }
  });

  const ver = document.querySelector('[data-version]');
  if (ver && idx.ornizoo_version) setText(ver, ` (ornizoo ${idx.ornizoo_version})`);
}

fetchJSON('data/index.json').then(applyData).catch((err) => {
  // Keep the numbers written into the page; say so in the console only.
  console.warn('ornithopter-zoo: using the numbers written into the page;', err.message);
});
