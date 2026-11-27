const $ = (id) => document.getElementById(id);
const form = $('search-form'), input = $('query');
const desktop = matchMedia('(min-width: 701px)');
const setExamples = () => { document.querySelector('.examples').open = desktop.matches; };
setExamples(); desktop.addEventListener('change', setExamples);
let data, expanded = false, controller, serial = 0, activeExample;
const ms = (value) => `${value.toFixed(1)} ms`;
function clearError() { $('error').hidden = true; input.removeAttribute('aria-invalid'); }
input.addEventListener('input', () => { clearError(); activeExample = null; });
function render() {
  for (const mode of ['bm25', 'reranker']) {
    const rows = data.results[mode], list = $(`${mode}-list`);
    list.replaceChildren(); $(`${mode}-empty`).hidden = rows.length !== 0;
    for (const row of rows.slice(0, expanded ? 50 : 5)) {
      const li = document.createElement('li'), body = document.createElement('div');
      const title = document.createElement('p'); title.className = 'product-title'; title.textContent = row.title;
      const meta = document.createElement('p'); meta.className = 'meta';
      const movement = document.createElement('span'); movement.className = 'movement';
      movement.textContent = row.bm25_rank === row.reranker_rank ? 'Same rank' : `BM25 ${row.bm25_rank} → ${row.reranker_rank}`;
      const label = document.createElement('span'); label.textContent = row.judgment ? `ESCI: ${row.judgment}` : 'Unjudged';
      const id = document.createElement('p'); id.className = 'meta product-id'; id.textContent = `US · ${row.product_id}`;
      const score = document.createElement('p'); score.className = 'meta';
      score.textContent = mode === 'bm25' ? `BM25 score ${row.bm25_score.toFixed(4)}` : `Expected ESCI gain ${row.reranker_score.toFixed(4)}`;
      meta.append(movement, label); body.append(title, meta, id, score); li.append(body); list.append(li);
    }
  }
  $('show-all').hidden = data.candidate_count <= 5;
  $('show-all').textContent = expanded ? 'Show first 5' : `Show all ${data.candidate_count}`;
}
function details(roundTrip) {
  const list = $('run-details'); list.replaceChildren();
  const entries = { ...data.identities, runtime: 'CPU / FP32 · 4 threads · batch ≤ 50 · max length 64',
    queue_ms: data.timing_ms.queue.toFixed(3), title_lookup_ms: data.timing_ms.lookup.toFixed(3),
    formatting_ms: data.timing_ms.format.toFixed(3), browser_round_trip_ms: roundTrip.toFixed(1) };
  for (const [key, value] of Object.entries(entries)) {
    const term = document.createElement('dt'), definition = document.createElement('dd');
    term.textContent = key.replaceAll('_', ' '); definition.textContent = value; list.append(term, definition);
  }
}
form.addEventListener('submit', async (event) => {
  event.preventDefault(); clearError(); const query = input.value.trim();
  if (!query) { $('error').textContent = 'Enter a search query.'; $('error').hidden = false; input.setAttribute('aria-invalid', 'true'); input.focus(); return; }
  const request = ++serial; controller?.abort(); controller = new AbortController();
  $('submit').disabled = true; $('results').setAttribute('aria-busy', 'true'); $('status').textContent = `Searching for “${query}”…`;
  const started = performance.now();
  try {
    const response = await fetch(`/api/search?${new URLSearchParams({q:query, mode:'compare'})}`, {signal:controller.signal});
    const payload = await response.json();
    if (!response.ok) {
      const error = new Error(payload.error?.message || 'Search could not finish. Try again.');
      error.invalidQuery = response.status === 422 && ['EMPTY_QUERY','INVALID_QUERY','QUERY_TOO_LONG','TOO_MANY_TERMS'].includes(payload.error?.code);
      throw error;
    }
    if (request !== serial) return;
    data = payload; expanded = false; render(); details(performance.now() - started);
    $('retrieval').textContent = ms(data.timing_ms.retrieval); $('rerank').textContent = ms(data.timing_ms.rerank); $('total').textContent = ms(data.timing_ms.server_total);
    $('results-title').textContent = `Results for “${data.query}”`;
    $('status').textContent = data.candidate_count ? `${data.candidate_count} shared candidates · first ${Math.min(5,data.candidate_count)} per ranking.` : 'No catalog matches. Both rankings are empty.';
    const example = activeExample?.query === query ? activeExample : null;
    $('case-note').hidden = !example; $('case-note').textContent = example?.note || '';
    history.replaceState(null, '', `/?${new URLSearchParams({q:query})}`);
  } catch (error) {
    if (error.name === 'AbortError' || request !== serial) return;
    $('error').textContent = error.message === 'Failed to fetch' ? 'Cannot reach the local server. Your query is preserved; try again.' : error.message;
    $('error').hidden = false;
    if (error.invalidQuery) input.setAttribute('aria-invalid','true');
    else input.removeAttribute('aria-invalid');
    input.focus();
    $('status').textContent = data ? 'Search failed. Previous results remain below.' : 'Search failed. Try again.';
  } finally {
    if (request === serial) { $('submit').disabled = false; $('results').setAttribute('aria-busy', 'false'); }
  }
});
$('show-all').addEventListener('click', () => { expanded = !expanded; render(); $('status').textContent = `Showing ${expanded ? data.candidate_count : Math.min(5,data.candidate_count)} of ${data.candidate_count} shared candidates in each ranking.`; });
document.querySelectorAll('input[name=view]').forEach((radio) => radio.addEventListener('change', () => { document.querySelector('.rankings').dataset.view = radio.value; }));
$('examples').addEventListener('click', (event) => { const button = event.target.closest('button'); if (!button) return; activeExample = button.example; input.value = activeExample.query; form.requestSubmit(); });
async function init() {
  try {
    const [health, examples] = await Promise.all(['/api/health','/api/examples'].map(async (url) => { const response = await fetch(url); if (!response.ok) throw new Error('Startup failed'); return response.json(); }));
    $('catalog-scope').textContent = `${health.catalog_products.toLocaleString('en-US')} US products`;
    for (const example of examples.examples) { const button = document.createElement('button'); button.type='button'; button.textContent=example.label; button.example=example; $('examples').append(button); }
    input.value = new URLSearchParams(location.search).get('q') || input.value;
    form.requestSubmit();
  } catch { $('status').textContent = 'Local server unavailable. Submit a query to retry.'; $('results').setAttribute('aria-busy','false'); }
}
init();
