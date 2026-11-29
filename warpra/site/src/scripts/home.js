// Home page behaviour shared by the Weftra and Warpra sites: theme toggle, the loom background,
// the "how you use it" steps and the copy button. The product comes from html[data-product].

const $ = (id) => document.getElementById(id);
const root = document.documentElement;
const reduceMotion = matchMedia('(prefers-reduced-motion: reduce)').matches;

// ---- theme toggle (same storage key as the docs) ----
const themeBtn = $('theme');
const label = () => (themeBtn.textContent = root.dataset.theme === 'dark' ? 'Light' : 'Dark');
label();
themeBtn.addEventListener('click', () => {
	const next = root.dataset.theme === 'dark' ? 'light' : 'dark';
	root.dataset.theme = next;
	localStorage.setItem('starlight-theme', next);
	label();
});

// ---- copy the install command ----
const copy = $('copy');
copy?.addEventListener('click', () => {
	navigator.clipboard?.writeText($('install-cmd').textContent.trim());
	copy.textContent = 'Copied';
	setTimeout(() => (copy.textContent = 'Copy'), 1400);
});

// ---- "how you use it": tabs with a code panel ----
const stepButtons = [...document.querySelectorAll('[data-step]')];
const showStep = (i) => {
	stepButtons.forEach((b, j) => b.setAttribute('aria-selected', String(i === j)));
	const tpl = $(`step-${i}`);
	$('panel-code').textContent = tpl.dataset.code;
	$('panel-cap').textContent = tpl.dataset.cap;
};
stepButtons.forEach((b, i) => b.addEventListener('click', () => showStep(i)));
if (stepButtons.length) showStep(0);

// ---- the loom: threads behind the hero that part around the pointer ----
// Weftra: horizontal (weft) threads. Warpra: vertical (warp) threads.
const canvas = $('loom');
if (canvas) {
	const hero = canvas.parentElement;
	const horizontal = root.dataset.product !== 'warpra';
	const pointer = { x: -1e4, y: -1e4 };
	let dpr = 1;
	const resize = () => {
		dpr = Math.min(devicePixelRatio || 1, 2);
		canvas.width = hero.clientWidth * dpr;
		canvas.height = hero.clientHeight * dpr;
		if (reduceMotion) draw(0);
	};
	hero.addEventListener('pointermove', (e) => {
		const r = canvas.getBoundingClientRect();
		pointer.x = (e.clientX - r.left) * dpr;
		pointer.y = (e.clientY - r.top) * dpr;
	});
	hero.addEventListener('pointerleave', () => (pointer.x = pointer.y = -1e4));
	let visible = true;
	new IntersectionObserver(([e]) => (visible = e.isIntersecting)).observe(hero);

	function draw(t) {
		const ctx = canvas.getContext('2d');
		const W = canvas.width;
		const H = canvas.height;
		const cs = getComputedStyle(root);
		const thread = cs.getPropertyValue('--thread').trim();
		const acc = cs.getPropertyValue('--acc').trim();
		ctx.clearRect(0, 0, W, H);
		const gap = 16 * dpr;
		const count = Math.ceil((horizontal ? H : W) / gap);
		const len = horizontal ? W : H;
		const sigma = 120 * dpr;
		for (let i = 0; i <= count; i++) {
			const base = i * gap;
			const lit = i % 9 === 4;
			ctx.beginPath();
			for (let s = 0; s <= len; s += 8 * dpr) {
				const x = horizontal ? s : base;
				const y = horizontal ? base : s;
				const dx = x - pointer.x;
				const dy = y - pointer.y;
				const push = 22 * dpr * Math.exp(-(dx * dx + dy * dy) / (2 * sigma * sigma));
				const wave = reduceMotion ? 0 : Math.sin(s / (90 * dpr) + t * 0.8 + i * 0.6) * 1.6 * dpr;
				const off = push * Math.sign((horizontal ? dy : dx) || 1) + wave;
				if (horizontal) s ? ctx.lineTo(x, y + off) : ctx.moveTo(x, y + off);
				else s ? ctx.lineTo(x + off, y) : ctx.moveTo(x + off, y);
			}
			ctx.strokeStyle = lit ? acc : thread;
			ctx.globalAlpha = lit ? 0.3 : 1;
			ctx.lineWidth = (lit ? 1.5 : 1) * dpr;
			ctx.stroke();
			ctx.globalAlpha = 1;
			if (lit && !reduceMotion) {
				// a pulse of data travelling along the lit threads
				const p = ((t * 0.18 + i * 0.13) % 1) * len;
				const x = horizontal ? p : base;
				const y = horizontal ? base : p;
				const g = ctx.createRadialGradient(x, y, 0, x, y, 26 * dpr);
				g.addColorStop(0, acc);
				g.addColorStop(1, 'transparent');
				ctx.fillStyle = g;
				ctx.globalAlpha = 0.45;
				ctx.fillRect(x - 30 * dpr, y - 30 * dpr, 60 * dpr, 60 * dpr);
				ctx.globalAlpha = 1;
			}
		}
	}
	resize();
	addEventListener('resize', resize);
	new MutationObserver(() => reduceMotion && draw(0)).observe(root, { attributes: true, attributeFilter: ['data-theme'] });
	if (!reduceMotion) {
		const t0 = performance.now();
		const frame = (now) => {
			if (visible) draw((now - t0) / 1000);
			requestAnimationFrame(frame);
		};
		requestAnimationFrame(frame);
	}
}
