// The Warpra hero demo: the code lights up as the graph runs, the run pauses for a person, and the saved
// steps can be revisited. It is a scripted animation (the window says "demo").

const $ = (id) => document.getElementById(id);
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
let saved = [];
let resume = null;

function showState(s, changed = []) {
	const lines = Object.entries(s).map(([k, v]) => {
		const line = `  "${k}": ${JSON.stringify(v)}`;
		return changed.includes(k) ? `<span class="chg">${line}</span>` : line;
	});
	$('state').innerHTML = `state {\n${lines.join(',\n')}\n}`;
}
function mark(node) {
	document.querySelectorAll('.gn').forEach((g) => g.classList.remove('cur'));
	if (node) $(`n-${node}`).classList.add('cur');
	$('code')
		.querySelectorAll('.ln')
		.forEach((l) => l.classList.toggle('hl', !!node && l.dataset.n === node));
}
function timeline(sel) {
	const names = ['start', 'check order', 'approve', 'refund'];
	$('tl').innerHTML =
		'<span>Saved steps</span>' +
		names
			.map(
				(name, i) =>
					`<button type="button" class="ck ${saved[i] ? 'saved' : ''} ${sel === i ? 'sel' : ''}" data-i="${i}" ${saved[i] ? '' : 'disabled'} aria-label="Saved step ${i}: ${name}"><i></i>${name}</button>`,
			)
			.join('');
	$('tl')
		.querySelectorAll('.ck')
		.forEach((b) =>
			b.addEventListener('click', () => {
				const i = Number(b.dataset.i);
				if (!saved[i]) return;
				showState(saved[i]);
				timeline(i);
				$('wst').textContent = `demo · viewing saved step ${i}`;
			}),
		);
}
showState({ order: null, decision: null });
timeline(-1);
$('yes').addEventListener('click', () => resume && resume(true));
$('no').addEventListener('click', () => resume && resume(false));

$('wrun').addEventListener('click', async () => {
	$('wrun').disabled = true;
	$('ask').classList.remove('show');
	document.querySelectorAll('.gn').forEach((g) => g.classList.remove('cur', 'done'));
	document.querySelectorAll('.ge').forEach((e) => e.classList.remove('done'));
	saved = [];
	let s = { order: null, decision: null };
	showState(s);
	saved[0] = { ...s };
	timeline(0);
	$('wst').textContent = 'demo · running';
	$('e0').classList.add('done');
	mark('check');
	await sleep(900);
	s = { ...s, order: { id: 4471, total: 129 } };
	showState(s, ['order']);
	$('n-check').classList.add('done');
	saved[1] = { ...s };
	timeline(1);
	$('e1').classList.add('done');
	mark('approve');
	await sleep(600);
	$('wst').textContent = 'demo · paused, waiting for you';
	$('ask').classList.add('show');
	$('yes').focus({ preventScroll: true });
	const ok = await new Promise((r) => (resume = r));
	resume = null;
	$('ask').classList.remove('show');
	$('wst').textContent = 'demo · resumed from the saved step';
	s = { ...s, decision: ok };
	showState(s, ['decision']);
	$('n-approve').classList.add('done');
	saved[2] = { ...s };
	timeline(2);
	await sleep(500);
	if (ok) {
		$('e2').classList.add('done');
		mark('refund');
		await sleep(900);
		s = { ...s, refunded: 129 };
		showState(s, ['refunded']);
		$('n-refund').classList.add('done');
		saved[3] = { ...s };
	}
	$('e3').classList.add('done');
	mark(null);
	timeline(ok ? 3 : 2);
	$('wst').textContent = 'demo · done, click a saved step to rewind';
	$('wrun').disabled = false;
});
