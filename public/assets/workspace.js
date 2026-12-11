const $ = (id) => document.getElementById(id);
const esc = (value) => String(value ?? '').replace(/[&<>"']/g, (character) => ({
  '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;',
}[character]));
const labels = {
  baseline: 'Frequency baseline', lightgbm: 'Boosted trees',
  regularized: 'Regularized presence', poisson: 'Poisson count',
  poisson_prize_90d: 'Poisson Prize 90d comparison', ensemble: 'Ensemble',
  plain_frequency_90d: 'Issued Top-3 · Frequency 90d', factored_eb: 'Factored EB',
};
const descriptions = {
  baseline: 'Ranks numbers by trailing frequency.',
  lightgbm: 'A boosted presence estimate for the next date.',
  regularized: 'A regularized presence model for comparison.',
  poisson: 'Repeat-inclusive expected occurrence count.',
  poisson_prize_90d: 'Comparison: prize-level LightGBM Poisson model trained on a rolling 90-day window.',
  plain_frequency_90d: 'Issued Top-3: trailing 90-calendar-day occurrence counts, ties by ascending ending.',
  factored_eb: 'Frozen pooled digit model: 365 calendar days and alpha 5000.',
  ensemble: 'A blended view across available model scores.',
};
const chartColors = ['#315BE8', '#16A36A', '#E28A16', '#8B5CF6', '#D64A67'];
const CONFIRMED_STORAGE_KEY = 'xsmb.confirmedTop3Forecasts.v1';
const MAX_QUERY_RANGE_DAYS = 365;
let sourceData = [];
let sourceRevision = null;
let selectedSourceId = 'live';
let runs = [];
let latestPayload = null;
let latestAnalytics = null;
let latestConfirmedPayload = null;
let latestAssumptionAnalytics = null;
let chartViewport = { start: 0, end: null };
const selectedConfirmationIds = new Set();

for (const id of ['model', 'setupModel']) {
  const select = $(id);
  if (select && !select.querySelector('option[value="poisson_prize_90d"]')) {
    const option = document.createElement('option');
    option.value = 'poisson_prize_90d';
    option.textContent = 'Poisson Prize 90d comparison';
    select.insertBefore(option, select.querySelector('option[value="all"]'));
  }
}

function setPage(view) {
  document.querySelectorAll('.page').forEach((item) => { item.hidden = item.id !== `page-${view}`; });
  document.querySelectorAll('[data-view]').forEach((button) => {
    button.classList.toggle('active', button.dataset.view === view);
  });
  const names = {
    overview: 'Overview', setup: 'Forecast setup', results: 'Results',
    compare: 'Compare models', analytics: 'Chart analysis', history: 'Run history',
    methodology: 'Methodology & safety',
  };
  $('crumbTitle').textContent = names[view] || 'Overview';
  window.scrollTo({ top: 0, behavior: 'smooth' });
}

function setConnection(text, offline = false) {
  $('connection').classList.toggle('offline', offline);
  $('connection').innerHTML = `<span class="status-dot"></span>${esc(text)}`;
}

function isoDay(date) { return date.toISOString().slice(0, 10); }
function drawClock(now = new Date()) {
  return Number.isNaN(now.getTime()) ? '' : new Date(now.getTime() + 7 * 3600000).toISOString();
}
function addDays(isoDate, amount) {
  const date = new Date(`${isoDate}T00:00:00Z`);
  date.setUTCDate(date.getUTCDate() + amount);
  return isoDay(date);
}
function inclusiveDays(start, end) {
  return Math.floor((new Date(`${end}T00:00:00Z`) - new Date(`${start}T00:00:00Z`)) / 86400000) + 1;
}
function currentAnalyticsMode() { return $('analyticsMode')?.value || 'confirmed'; }
function selectedSource() { return sourceData.find((source) => source.id === selectedSourceId); }

function updateAnalyticsDates() {
  const source = selectedSource();
  if (!source?.last_date || !$('analyticsPeriod')) return;
  const period = $('analyticsPeriod').value;
  const length = period === 'custom' ? null : Number(period);
  $('analyticsStart').min = source.first_date || '';
  $('analyticsStart').max = source.last_date;
  if (length) {
    $('analyticsEnd').value = source.last_date;
    $('analyticsStart').value = addDays(source.last_date, -(length - 1));
  }
  updateAnalyticsEndLimits();
}

function updateAnalyticsEndLimits() {
  const source = selectedSource();
  const start = $('analyticsStart').value;
  const sourceMax = source?.last_date || '';
  $('analyticsEnd').min = start ? addDays(start, 1) : source?.first_date || '';
  const rangeMax = start ? addDays(start, MAX_QUERY_RANGE_DAYS - 1) : sourceMax;
  $('analyticsEnd').max = sourceMax && rangeMax
    ? (sourceMax < rangeMax ? sourceMax : rangeMax)
    : sourceMax || rangeMax;
}

function loadConfirmedForecasts() {
  try {
    const parsed = JSON.parse(localStorage.getItem(CONFIRMED_STORAGE_KEY) || '[]');
    return Array.isArray(parsed) ? parsed : [];
  } catch (_error) {
    return [];
  }
}

function storeConfirmedForecasts(records) {
  localStorage.setItem(CONFIRMED_STORAGE_KEY, JSON.stringify(records));
}

function confirmedForDate(targetDate, modelId) {
  return loadConfirmedForecasts().find((record) => record.source === selectedSourceId && record.target_date === targetDate && record.model_id === modelId);
}

function updateSource(item) {
  if (!item) return;
  if (item.id !== selectedSourceId) {
    latestAssumptionAnalytics = null;
    latestConfirmedPayload = null;
  }
  selectedSourceId = item.id;
  $('source').value = item.id;
  $('setupSource').value = item.id;
  $('analyticsSource').value = item.id;
  const target = item.next_date || '';
  $('overviewSource').textContent = item.last_date ? `${item.label} · through ${item.last_date}` : item.label;
  $('sourceHint').textContent = item.last_date
    ? `${Number(item.days || 0).toLocaleString()} observed days · through ${item.last_date}`
    : 'Source metadata unavailable';
  $('target').value = target;
  $('target').max = target;
  $('targetEnd').value = '';
  $('targetEnd').max = target;
  $('setupTarget').value = target;
  $('setupTarget').max = target;
  $('setupTargetEnd').value = '';
  $('setupTargetEnd').max = target;
  updateRangeLimits('target', 'targetEnd');
  updateRangeLimits('setupTarget', 'setupTargetEnd');
  $('latestMetric').textContent = item.last_date || '--';
  $('latestDetail').textContent = item.days ? `${Number(item.days).toLocaleString()} observed days` : 'Source unavailable';
  $('dataStatus').textContent = item.error || `${Number(item.days || 0).toLocaleString()} ${item.kind === 'local' ? 'local' : 'GitHub'} rows passed validation.`;
  $('readyStatus').textContent = target ? `Ready for target ${target}.` : 'Target date unavailable.';
  $('setupDataCheck').textContent = item.error || `${Number(item.days || 0).toLocaleString()} ${item.kind === 'local' ? 'local' : 'GitHub'} rows passed validation.`;
  $('setupDateCheck').textContent = target ? `Next forecast date is ${target}.` : 'The selected source is unavailable.';
  updateAnalyticsDates();
}

function fillSources() {
  const options = sourceData.map((source) => `<option value="${esc(source.id)}">${esc(source.label)}${source.last_date ? ` · through ${esc(source.last_date)}` : ''}</option>`).join('');
  $('source').innerHTML = options;
  $('setupSource').innerHTML = options;
  $('analyticsSource').innerHTML = options;
  const chosen = (selectedSource()?.last_date && selectedSource())
    || sourceData.find((source) => source.last_date)
    || selectedSource() || sourceData[0];
  if (chosen) {
    $('source').value = chosen.id;
    $('setupSource').value = chosen.id;
    updateSource(chosen);
  }
  $('source').disabled = false;
  $('setupSource').disabled = false;
  $('analyticsSource').disabled = false;
}

async function loadSources() {
  const response = await fetch('/api/sources', { cache: 'no-store' });
  const payload = await response.json();
  if (!response.ok) throw new Error(payload.error || 'Unable to load data sources.');
  sourceData = payload.sources || [];
  if (!sourceData.some((source) => source.last_date)) {
    throw new Error('No validated data source is available.');
  }
  fillSources();
  $('status').textContent = 'Ready to forecast.';
  setConnection('API ready');
  if (currentAnalyticsMode() === 'confirmed') {
    await refreshConfirmedAnalytics({ quiet: true }).catch((error) => {
      $('analyticsStatus').textContent = error.message;
      $('analyticsStatus').classList.add('error');
    });
  }
}

async function refreshSelectedSource() {
  const button = $('refreshSource');
  const originalText = button.textContent;
  $('status').classList.remove('error');
  button.disabled = true;
  button.textContent = 'Refreshing source...';
  setConnection('Refreshing source');
  try {
    const response = await fetch('/api/sources/refresh', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ source: selectedSourceId }),
    });
    const payload = await response.json();
    if (!response.ok) throw new Error(payload.error || 'Source refresh failed.');
    sourceRevision = payload.source_revision;
    sourceData = sourceData.map((source) => source.id === payload.source.id ? payload.source : source);
    fillSources();
    const refresh = payload.refresh || {};
    const message = refresh.changed
      ? `Added ${Number(refresh.added_days || 0)} day${Number(refresh.added_days || 0) === 1 ? '' : 's'}; latest draw is ${refresh.current_last_date}.`
      : `${payload.source.label} is current through ${refresh.current_last_date}.`;
    $('status').classList.remove('error');
    $('status').textContent = message;
    $('dataStatus').textContent = message;
    $('analyticsStatus').textContent = message;
    setConnection('Source refreshed');
    if (currentAnalyticsMode() === 'confirmed') {
      await refreshConfirmedAnalytics({ quiet: true }).catch((error) => {
        $('analyticsStatus').textContent = error.message;
        $('analyticsStatus').classList.add('error');
      });
    } else {
      $('analyticsStatus').textContent = `${message} Rerun the assumption chart to include any source changes.`;
    }
  } catch (error) {
    $('status').textContent = error.message;
    $('status').classList.add('error');
    setConnection('Refresh failed', true);
    throw error;
  } finally {
    button.disabled = false;
    button.textContent = originalText;
  }
}

function isRangeModel(id = 'model') {
  return ['poisson_prize_90d', 'plain_frequency_90d', 'factored_eb'].includes($(id).value);
}
function updateRangeLimits(startId, endId) {
  const start = $(startId).value;
  const sourceMax = selectedSource()?.next_date || '';
  $(endId).min = start ? addDays(start, 1) : '';
  const rangeMax = start ? addDays(start, MAX_QUERY_RANGE_DAYS - 1) : sourceMax;
  $(endId).max = sourceMax && rangeMax
    ? (sourceMax < rangeMax ? sourceMax : rangeMax)
    : sourceMax || rangeMax;
}
function syncRangeControls() {
  const mainPrize = isRangeModel('model');
  const setupPrize = isRangeModel('setupModel');
  $('targetEnd').disabled = !mainPrize;
  $('setupTargetEnd').disabled = !setupPrize;
  $('targetEnd').parentElement.querySelector('.hint').textContent = mainPrize
    ? 'Optional end date; ranges are limited to 365 days and processed in 31-day batches.'
    : 'Date ranges are available for the three prize-based models.';
  $('setupTargetEnd').parentElement.querySelector('.hint').textContent = setupPrize
    ? 'Optional end date; ranges are limited to 365 days and processed in 31-day batches.'
    : 'Date ranges are available for the three prize-based models.';
  if (!mainPrize) $('targetEnd').value = '';
  if (!setupPrize) $('setupTargetEnd').value = '';
  updateRangeLimits('target', 'targetEnd');
  updateRangeLimits('setupTarget', 'setupTargetEnd');
  for (const [modelId, daysId] of [['model', 'days'], ['setupModel', 'setupDays']]) {
    const fixed = { poisson_prize_90d: '90', plain_frequency_90d: '90', factored_eb: '365' }[$(modelId).value];
    if (fixed) $(daysId).value = fixed;
    $(daysId).disabled = Boolean(fixed);
  }
}
function getBody() {
  const prize = isRangeModel();
  return {
    source: selectedSourceId, model: $('model').value, top_k: Number($('topk').value),
    test_days: Number($('days').value), target_date: $('target').value || null,
    target_end_date: prize ? ($('targetEnd').value || null) : null,
    source_revision: sourceRevision,
  };
}
async function postForecast(body) {
  const response = await fetch('/api/forecast', {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
  });
  const payload = await response.json();
  if (!response.ok) throw new Error(payload.error || 'Forecast failed.');
  return payload;
}

async function postJson(url, body) {
  const response = await fetch(url, {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
  });
  const payload = await response.json();
  if (!response.ok) throw new Error(payload.error || 'Request failed.');
  return payload;
}

function confirmationEligibility(payload) {
  if (Array.isArray(payload.results)) return 'Date ranges cannot be confirmed.';
  if (!['poisson_prize_90d', 'plain_frequency_90d', 'factored_eb'].includes(payload.model)) return 'Confirmation is available for the three prize-based models.';
  if (Number(payload.top_k) !== 3) return 'Confirmed research is fixed to Top-3.';
  const predictions = payload.forecasts?.[payload.model] || [];
  if (predictions.length !== 3) return 'The forecast must contain exactly three distinct numbers.';
  if (!payload.target_date || !payload.data_through_date
      || payload.target_date !== addDays(payload.data_through_date, 1)) {
    return 'Only a next-day forecast using the immediately preceding draw can be confirmed.';
  }
  if (payload.target_date > drawClock().slice(0, 10)) return 'Confirm on the target draw date.';
  return null;
}

async function confirmLatestForecast(payload) {
  const predictions = payload.forecasts[payload.model];
  const response = await postJson('/api/confirmed/confirm', {
    source: payload.source, model_id: payload.model, top_k: 3,
    target_date: payload.target_date, data_through_date: payload.data_through_date,
    numbers: predictions.map((entry) => entry.number),
  });
  const records = loadConfirmedForecasts();
  if (records.some((record) => record.source === response.record.source && record.target_date === response.record.target_date && record.model_id === response.record.model_id)) {
    throw new Error('This model already has a confirmation for this target date.');
  }
  records.push(response.record);
  records.sort((left, right) => left.target_date.localeCompare(right.target_date));
  storeConfirmedForecasts(records);
  return response.record;
}

function openAddConfirmationDialog() {
  const source = selectedSource();
  if (!source?.first_date || !source.next_date) {
    $('analyticsStatus').textContent = 'Source dates are unavailable; refresh the selected source and try again.';
    $('analyticsStatus').classList.add('error');
    return;
  }
  const dateInput = $('addConfirmationDate');
  dateInput.min = addDays(source.first_date, 1);
  dateInput.max = source.next_date;
  dateInput.value = source.next_date;
  $('addConfirmationSource').textContent = `Forecast source: ${source.label}.`;
  $('addConfirmationStatus').textContent = '';
  $('addConfirmationStatus').classList.remove('error');
  $('addConfirmationDialog').showModal();
}

async function saveDateConfirmation(event) {
  event.preventDefault();
  const date = $('addConfirmationDate').value;
  const model = $('addConfirmationModel').value;
  const status = $('addConfirmationStatus');
  const button = $('saveAddConfirmation');
  status.classList.remove('error');
  button.disabled = true;
  status.textContent = 'Generating and validating the selected date forecast...';
  try {
    if (loadConfirmedForecasts().some((record) =>
      record.source === selectedSourceId && record.target_date === date && record.model_id === model
    )) {
      throw new Error('This model already has a confirmation for the selected date.');
    }
    const payload = await postForecast({
      source: selectedSourceId,
      model,
      top_k: 3,
      test_days: model === 'factored_eb' ? 365 : 90,
      target_date: date,
      target_end_date: null,
      source_revision: sourceRevision,
    });
    const reason = confirmationEligibility(payload);
    if (reason) throw new Error(reason);
    await confirmLatestForecast(payload);
    $('addConfirmationDialog').close();
    $('addConfirmationForm').reset();
    try {
      await refreshConfirmedAnalytics({ quiet: true });
      $('analyticsStatus').textContent = `Added ${date} to the confirmation ledger.`;
      setConnection('API ready');
    } catch (error) {
      $('analyticsStatus').textContent = `Saved ${date} in this browser, but could not refresh the ledger: ${error.message}`;
      $('analyticsStatus').classList.add('error');
    }
  } catch (error) {
    status.textContent = error.message || 'Could not add the selected date.';
    status.classList.add('error');
  } finally {
    button.disabled = false;
  }
}

function renderForecastConfirmation(payload) {
  const container = $('forecastConfirmation');
  const reason = confirmationEligibility(payload);
  const existing = payload.target_date ? confirmedForDate(payload.target_date, payload.model) : null;
  if (reason && !existing) {
    container.hidden = false;
    container.innerHTML = `<article class="panel confirmation-card"><div class="panel-head"><div><h2>Confirm this forecast</h2><p>Single-date Top-3 forecasts can enter the confirmation ledger.</p></div><span class="eyebrow">Not eligible</span></div><div class="notice">${esc(reason)}</div></article>`;
    return;
  }
  if (!payload.target_date) {
    container.hidden = true;
    container.innerHTML = '';
    return;
  }
  const record = existing || {
    numbers: (payload.forecasts?.[payload.model] || []).map((entry) => entry.number),
  };
  const ledgerEntry = existing && latestConfirmedPayload?.records?.find((row) => row.confirmation_id === existing.confirmation_id);
  const entryClock = drawClock(existing ? new Date(existing.confirmed_at_utc) : new Date());
  const retrospective = ledgerEntry ? ledgerEntry.confirmation_kind === 'retrospective'
    : existing?.confirmation_kind === 'retrospective' || payload.target_date !== entryClock.slice(0, 10)
      || entryClock.slice(11, 16) >= '18:00' || (!existing && payload.target_date <= selectedSource()?.last_date);
  const settled = ledgerEntry?.status === 'settled' ? ledgerEntry : null;
  const outcome = settled
    ? `Actual matches: ${settled.matching_numbers.length ? settled.matching_numbers.map((item) => `${item.number}x${item.count}`).join(', ') : 'none'}. ${settled.hits} hit numbers, ${settled.paid_occurrences} paid occurrences, ${formatMoney(settled.receipts)} receipts, ${formatMoney(settled.profit)} profit (${(settled.profit / settled.stake * 100).toFixed(1)}% ROI).`
    : 'Open the confirmation ledger to see the comparison with the actual draw.';
  container.hidden = false;
  container.innerHTML = `<article class="panel confirmation-card"><div class="panel-head"><div><h2>Confirm this Top-3 forecast</h2><p>${retrospective ? 'This past-date entry is labeled retrospective in the ledger and compared with the actual draw.' : 'This unresolved-date entry will be scored when the draw becomes available.'}</p></div><span class="eyebrow">${existing ? 'Locked' : retrospective ? 'Retrospective' : 'Prospective'}</span></div><div class="confirmation-numbers">${record.numbers.map((number) => `<span class="number">${esc(number)}</span>`).join('')}</div><label class="confirmation-check"><input id="confirmForecast" type="checkbox" ${existing ? 'checked disabled' : ''}><span><strong>${existing ? 'Forecast confirmed' : retrospective ? 'I used these numbers for this past draw' : 'I confirm these three numbers for this draw'}</strong><span>${existing ? `Recorded ${esc(existing.confirmed_at_utc)}. It cannot be replaced in the app.` : retrospective ? 'This is a late attestation; it is not evidence of a pre-draw commitment.' : 'Checking this box records the forecast before the result and locks the numbers in this browser.'}</span></span></label><div class="confirmation-status" id="confirmationStatus">${existing ? esc(outcome) : 'Not confirmed; this date currently has no stake or performance impact.'}</div></article>`;
  if (existing) return;
  $('confirmForecast').addEventListener('change', async (event) => {
    if (!event.target.checked) return;
    const status = $('confirmationStatus');
    event.target.disabled = true;
    status.classList.remove('error');
    status.textContent = 'Checking the live source and recording confirmation...';
    try {
      await confirmLatestForecast(payload);
    } catch (error) {
      event.target.checked = false;
      event.target.disabled = false;
      status.textContent = error.message;
      status.classList.add('error');
      return;
    }
    try {
      await refreshConfirmedAnalytics({ quiet: true });
      renderForecastConfirmation(payload);
    } catch (error) {
      renderForecastConfirmation(payload);
      $('confirmationStatus').textContent = `Saved in this browser. Settlement could not be refreshed: ${error.message}`;
    }
  });
}

function summarizeSeries(model) {
  const series = [...(model.series || [])].sort((left, right) => left.date.localeCompare(right.date));
  let cumulativeCost = 0;
  let cumulativeProfit = 0;
  let runningPeak = 0;
  let maxDrawdown = 0;
  let totalHits = 0;
  let daysWithHit = 0;
  let precision = 0;
  let recall = 0;
  let receipts = 0;
  series.forEach((row) => {
    cumulativeCost += Number(row.stake || 0);
    cumulativeProfit += Number(row.profit || 0);
    receipts += Number(row.receipts || 0);
    totalHits += Number(row.hits || 0);
    daysWithHit += Number(row.hits || 0) > 0 ? 1 : 0;
    precision += Number(row.precision_at_k || 0);
    recall += Number(row.recall_at_k || 0);
    runningPeak = Math.max(runningPeak, cumulativeProfit);
    maxDrawdown = Math.max(maxDrawdown, runningPeak - cumulativeProfit);
    row.cumulative_profit = cumulativeProfit;
    row.cumulative_roi = cumulativeCost ? cumulativeProfit / cumulativeCost : 0;
    row.drawdown = runningPeak - cumulativeProfit;
  });
  const days = series.length;
  return {
    ...model, series,
    summary: {
      days, days_with_hit: daysWithHit, hit_rate: days ? daysWithHit / days : 0,
      total_hits: totalHits, mean_hits: days ? totalHits / days : 0,
      precision_at_k: days ? precision / days : 0, recall_at_k: days ? recall / days : 0,
      total_stake: cumulativeCost, total_receipts: receipts, total_profit: cumulativeProfit,
      roi: cumulativeCost ? cumulativeProfit / cumulativeCost : 0, max_drawdown: maxDrawdown,
    },
  };
}

function mergeAnalytics(envelopes, selectedIds = null) {
  const models = new Map();
  envelopes.filter(Boolean).forEach((envelope) => {
    (envelope.models || []).forEach((model) => {
      if (selectedIds && !selectedIds.includes(model.model_id)) return;
      const existing = models.get(model.model_id) || {
        model_id: model.model_id,
        model_name: model.model_name || labels[model.model_id] || model.model_id,
        series: [],
      };
      existing.series.push(...(model.series || []));
      models.set(model.model_id, existing);
    });
  });
  const normalized = [...models.values()].map((model) => {
    const unique = new Map(model.series.map((row) => [row.date, row]));
    return summarizeSeries({ ...model, series: [...unique.values()] });
  });
  const dates = normalized.flatMap((model) => model.series.map((row) => row.date)).sort();
  return {
    schema_version: '1.0', granularity: 'day', currency: 'VND',
    period: { start_date: dates[0] || null, end_date: dates.at(-1) || null },
    payout_assumptions: {
      stake_per_selection: 27000, gross_payout_per_occurrence: 99000,
      payout_mode: 'per_occurrence',
    },
    models: normalized,
  };
}

async function fetchModelRange(body, progress) {
  const end = new Date(`${body.target_end_date}T00:00:00Z`);
  let cursor = new Date(`${body.target_date}T00:00:00Z`);
  const batches = [];
  const totalDays = Math.floor((end - cursor) / 86400000) + 1;
  const totalBatches = Math.ceil(totalDays / 31);
  let batchNumber = 0;
  while (cursor <= end) {
    batchNumber += 1;
    const batchEnd = new Date(cursor);
    batchEnd.setUTCDate(batchEnd.getUTCDate() + 30);
    if (batchEnd > end) batchEnd.setTime(end.getTime());
    if (end - batchEnd === 86400000) batchEnd.setUTCDate(batchEnd.getUTCDate() - 1);
    progress?.(batchNumber, totalBatches);
    batches.push(await postForecast({
      ...body, target_date: isoDay(cursor), target_end_date: isoDay(batchEnd),
    }));
    cursor = new Date(batchEnd);
    cursor.setUTCDate(cursor.getUTCDate() + 1);
  }
  if (batches.length === 1) return batches[0];
  return {
    ...batches[0], target_start_date: body.target_date, target_end_date: body.target_end_date,
    result_count: batches.reduce((sum, batch) => sum + Number(batch.result_count || 0), 0),
    excluded_dates: batches.flatMap((batch) => batch.excluded_dates || []),
    results: batches.flatMap((batch) => batch.results || []),
    analytics: mergeAnalytics(batches.map((batch) => batch.analytics)),
  };
}
async function fetchForecastPayload(body, progress) {
  if (body.target_date && body.target_end_date) {
    const days = inclusiveDays(body.target_date, body.target_end_date);
    if (days <= 1) throw new Error('End date must be after the start date.');
    if (days > MAX_QUERY_RANGE_DAYS) {
      throw new Error(`A forecast range may contain at most ${MAX_QUERY_RANGE_DAYS} calendar days.`);
    }
  }
  return ['poisson_prize_90d', 'plain_frequency_90d', 'factored_eb'].includes(body.model)
    && body.target_date && body.target_end_date
    ? fetchModelRange(body, progress) : postForecast(body);
}

async function runForecast(body, statusId = 'status') {
  const status = $(statusId);
  status.textContent = 'Running chronological validation...';
  status.classList.remove('error');
  setConnection('Computing');
  try {
    const payload = await fetchForecastPayload(body, (batch, total) => {
      status.textContent = `Running batch ${batch} of ${total}...`;
    });
    latestPayload = payload;
    const items = Array.isArray(payload.results) ? payload.results : [payload];
    const target = payload.target_date || `${payload.target_start_date} to ${payload.target_end_date}`;
    const numbers = items.length === 1
      ? Object.values(items[0].forecasts || {}).flat().map((item) => item.number).join(', ')
      : `${items.length} daily forecasts`;
    runs.unshift({ date: new Date().toLocaleString(), model: payload.model, target, numbers, source: selectedSource()?.label || selectedSourceId });
    runs = runs.slice(0, 20);
    renderResults(payload);
    renderComparison(payload);
    renderHistory();
    setPage('results');
    status.textContent = `Forecast complete: ${items.length} date${items.length === 1 ? '' : 's'}.`;
    setConnection('API ready');
    return payload;
  } catch (error) {
    status.textContent = error.message || 'Request failed.';
    status.classList.add('error');
    setConnection('Needs attention', true);
    throw error;
  }
}

function renderResults(payload) {
  const isRange = Array.isArray(payload.results);
  const items = isRange ? payload.results : [payload];
  const isFrequency = payload.model === 'plain_frequency_90d';
  const scoreLabel = isFrequency ? 'Occurrences in prior 90 days' : 'Rank scores';
  const scoreText = (score) => isFrequency ? String(Number(score)) : Number(score).toFixed(3);
  if (isRange) {
    const showGate = payload.model === 'factored_eb';
    const skipped = payload.excluded_dates || [];
    const skippedDetails = skipped.length
      ? `<details class="notice"><summary>Skipped dates (${skipped.length})</summary><p>${skipped.map(esc).join(', ')}</p><p>Each skipped target lacks its own completed draw or the immediately preceding calendar draw.</p></details>`
      : '';
    const rows = items.map((item) => {
      const predictions = item.forecasts?.[payload.model] || [];
      return `<tr><td><strong>${esc(item.target_date)}</strong></td><td>${predictions.map((entry) => `<span class="number">${esc(entry.number)}</span>`).join(' ')}</td><td>${predictions.map((entry) => scoreText(entry.score)).join(' · ')}</td>${showGate ? `<td>${item.gated_picks?.length ? item.gated_picks.map(esc).join(', ') : 'Abstain'} (p=${Number(item.uniformity_pvalue).toFixed(4)})</td>` : ''}<td>${esc(item.data_through_date || '--')} (${esc(item.forecast_horizon_days || 1)}d)</td><td>${esc(item.training_start_date)} to ${esc(item.training_end_date)}</td></tr>`;
    }).join('');
    $('resultCards').innerHTML = `<article class="panel"><div class="panel-head"><div><h2>Daily causal forecasts</h2><p>Each date uses its immediately preceding calendar draw. ${skipped.length} ineligible dates omitted.</p></div><span class="eyebrow">${items.length} dates</span></div>${skippedDetails}<div class="table-wrap"><table><thead><tr><th>Target date</th><th>Forecasted numbers (Top-3)</th><th>${scoreLabel}</th>${showGate ? '<th>EB gated policy</th>' : ''}<th>Data through</th><th>History window</th></tr></thead><tbody>${rows}</tbody></table></div></article>`;
  } else {
    const cards = Object.entries(payload.forecasts || {}).map(([model, predictions], index) => `<article class="result-card ${index === 0 ? 'featured' : ''}"><h3>${esc(labels[model] || model)}</h3><p>${esc(descriptions[model] || 'Primary forecast model.')}</p><div class="number-list">${predictions.map((entry) => `<span class="number">${esc(entry.number)}</span>`).join('')}</div><div class="score-row"><span>${model === 'plain_frequency_90d' ? 'Occurrences in prior 90 days' : 'Rank scores'}</span><strong>${predictions.map((entry) => model === 'plain_frequency_90d' ? String(Number(entry.score)) : Number(entry.score).toFixed(3)).join(' · ')}</strong></div>${model === 'factored_eb' ? `<div class="score-row"><span>Gated policy (p=${Number(payload.uniformity_pvalue).toFixed(4)})</span><strong>${payload.gated_picks?.length ? payload.gated_picks.map(esc).join(', ') : 'Abstain'}</strong></div>` : ''}${payload.evaluations?.[model]?.n_days ? `<div class="score-row" style="margin-top:10px"><span>Hit rate / ROI</span><strong>${(Number(payload.evaluations[model].hit_rate_at_k || 0) * 100).toFixed(1)}% / ${(Number(payload.payouts?.[model]?.roi || 0) * 100).toFixed(1)}%</strong></div>` : ''}</article>`).join('');
    $('resultCards').innerHTML = `<div class="result-grid">${cards || '<div class="empty"><strong>No forecast rows returned</strong></div>'}</div>`;
  }
  const targetText = isRange ? `${payload.target_start_date} to ${payload.target_end_date}` : (payload.target_date || '--');
  const cutoffText = isRange ? 'latest completed draw before each target' : (payload.data_through_date || payload.training_end_date || selectedSource()?.last_date || 'source cutoff');
  $('resultMeta').textContent = `Target${isRange ? 's' : ''}: ${targetText} / Forecast cutoff: ${cutoffText} / ${payload.test_days || 30}-day window`;
  $('runId').textContent = `#XS-${new Date().toISOString().slice(2, 10).replaceAll('-', '')}-${String(runs.length).padStart(3, '0')}`;
  $('interpretation').innerHTML = `<div class="interpret-row"><span>Forecast cutoff</span><strong>${esc(cutoffText)}</strong></div><div class="interpret-row"><span>Training window</span><strong>${esc(payload.test_days || 30)} days</strong></div><div class="interpret-row"><span>Target dates</span><strong>${items.length}</strong></div><div class="interpret-row"><span>Ranking size</span><strong>${esc(payload.top_k || $('topk').value)}</strong></div>`;
  $('download').hidden = false;
  $('download').onclick = () => downloadCsv(payload);
  renderForecastConfirmation(payload);
}

function renderComparison(payload) {
  const rows = Object.entries(payload.evaluations || {});
  if (!rows.length) {
    $('compareAlert').textContent = 'Run “Compare all models” to populate a shared comparison.';
    $('agreementBars').innerHTML = '<div class="empty"><div class="empty-mark">≋</div><strong>Comparison is waiting</strong><p>Run all models to see agreement and holdout performance.</p></div>';
    $('dailyBars').innerHTML = '<div class="subtle">No evaluation run yet.</div>';
    $('comparisonTable').innerHTML = '<div class="empty"><strong>No comparison rows yet</strong><p>Use the all-models option on Forecast setup.</p></div>';
    return;
  }
  $('compareAlert').textContent = 'All models use the same selected source cutoff, dates, and ranking size.';
  $('agreementBars').innerHTML = rows.map(([name, item]) => `<div class="bar-row"><span>${esc(labels[name] || name)}</span><span class="bar-track"><span class="bar-fill" style="width:${Math.max(4, Math.min(100, Number(item.hit_rate_at_k || 0) * 100))}%"></span></span><strong class="bar-value">${(Number(item.hit_rate_at_k || 0) * 100).toFixed(0)}%</strong></div>`).join('');
  $('dailyBars').innerHTML = rows.map(([name, item]) => `<div class="perf-row"><strong>${esc(labels[name] || name)}</strong><span>${Number(item.mean_hits || 0).toFixed(2)} mean hits/day</span><b>${(Number(item.precision_at_k || 0) * 100).toFixed(1)}%</b></div>`).join('');
  $('comparisonTable').innerHTML = `<table><thead><tr><th>Model</th><th>Hit rate</th><th>Precision@K</th><th>Mean hits/day</th><th>ROI</th></tr></thead><tbody>${rows.map(([name, item]) => `<tr><td><strong>${esc(labels[name] || name)}</strong></td><td>${(Number(item.hit_rate_at_k || 0) * 100).toFixed(1)}%</td><td>${(Number(item.precision_at_k || 0) * 100).toFixed(1)}%</td><td>${Number(item.mean_hits || 0).toFixed(2)}</td><td>${(Number(payload.payouts?.[name]?.roi || 0) * 100).toFixed(1)}%</td></tr>`).join('')}</tbody></table>`;
  const best = rows.reduce((left, right) => Number(right[1]?.hit_rate_at_k || 0) > Number(left[1]?.hit_rate_at_k || 0) ? right : left, rows[0]);
  const boosted = rows.find(([name]) => name === 'lightgbm');
  $('perfTrees').textContent = boosted ? `${(Number(boosted[1].hit_rate_at_k || 0) * 100).toFixed(1)}%` : '--';
  $('perfEnsemble').textContent = best ? `${(Number(payload.payouts?.[best[0]]?.roi || 0) * 100).toFixed(1)}%` : '--';
  $('roiMetric').textContent = best ? `${(Number(payload.payouts?.[best[0]]?.roi || 0) * 100).toFixed(1)}%` : '--';
}

function renderHistory() {
  const filter = $('historyFilter')?.value || 'all';
  const data = runs.filter((run) => filter === 'all' || run.model === filter);
  if (!data.length) {
    $('historyTable').innerHTML = '<div class="empty"><div class="empty-mark">↺</div><strong>No session runs</strong><p>Forecasts will appear here after you complete a run.</p></div>';
    return;
  }
  $('historyTable').innerHTML = `<table><thead><tr><th>Run time</th><th>Model</th><th>Target date</th><th>Source</th><th>Ranked output</th></tr></thead><tbody>${data.map((run) => `<tr><td>${esc(run.date)}</td><td><strong>${esc(labels[run.model] || run.model)}</strong></td><td>${esc(run.target)}</td><td>${esc(run.source)}</td><td>${esc(run.numbers)}</td></tr>`).join('')}</tbody></table>`;
}

function formatMoney(value) { return `${Math.round(Number(value || 0)).toLocaleString()} ₫`; }

function renderAnalyticsCharts() {
  const models = latestAnalytics?.models || [];
  renderLineChart('hitsChart', models, 'hits');
  renderLineChart('roiChart', models, 'cumulative_roi', true);
}

function changeChartZoom(scale, anchor = 0.5) {
  const dates = [...new Set((latestAnalytics?.models || []).flatMap((model) => model.series.map((row) => row.date)))].sort();
  if (!dates.length) return;
  const currentEnd = chartViewport.end ?? dates.length - 1;
  const currentLength = currentEnd - chartViewport.start + 1;
  const nextLength = Math.max(Math.min(7, dates.length), Math.min(dates.length, Math.round(currentLength * scale)));
  const center = chartViewport.start + anchor * (currentLength - 1);
  let start = Math.round(center - anchor * (nextLength - 1));
  start = Math.max(0, Math.min(dates.length - nextLength, start));
  chartViewport = { start, end: start + nextLength - 1 };
  renderAnalyticsCharts();
}

function panChart(offset) {
  const dates = [...new Set((latestAnalytics?.models || []).flatMap((model) => model.series.map((row) => row.date)))].sort();
  if (!dates.length) return;
  const end = chartViewport.end ?? dates.length - 1;
  const length = end - chartViewport.start + 1;
  const start = Math.max(0, Math.min(dates.length - length, chartViewport.start + offset));
  chartViewport = { start, end: start + length - 1 };
  renderAnalyticsCharts();
}

function renderLineChart(containerId, models, key, percent = false) {
  const container = $(containerId);
  const allDates = [...new Set(models.flatMap((model) => model.series.map((row) => row.date)))].sort();
  if (!allDates.length) {
    container.innerHTML = '<div class="chart-empty">No settled daily results in this period.</div>';
    return;
  }
  const endIndex = Math.min(chartViewport.end ?? allDates.length - 1, allDates.length - 1);
  const startIndex = Math.min(chartViewport.start, endIndex);
  chartViewport = { start: startIndex, end: endIndex };
  const dates = allDates.slice(startIndex, endIndex + 1);
  const visibleModels = models.map((model) => ({
    ...model,
    series: model.series.filter((row) => row.date >= dates[0] && row.date <= dates.at(-1)),
  }));
  const values = visibleModels.flatMap((model) => model.series.map((row) => Number(row[key] || 0)));
  const minimum = Math.min(0, ...values);
  let maximum = Math.max(0, ...values);
  if (minimum === maximum) maximum = minimum + 1;
  const width = 760;
  const showEveryDate = dates.length <= 31;
  const height = showEveryDate ? 340 : 300;
  const margin = { left: 48, right: 18, top: 18, bottom: showEveryDate ? 78 : 42 };
  const innerWidth = width - margin.left - margin.right;
  const innerHeight = height - margin.top - margin.bottom;
  const x = (date) => margin.left + (dates.length === 1 ? innerWidth / 2 : dates.indexOf(date) * innerWidth / (dates.length - 1));
  const y = (value) => margin.top + (maximum - value) * innerHeight / (maximum - minimum);
  const ticks = Array.from({ length: 5 }, (_, index) => minimum + (maximum - minimum) * index / 4);
  const grid = ticks.map((tick) => `<line class="chart-grid-line" x1="${margin.left}" x2="${width - margin.right}" y1="${y(tick)}" y2="${y(tick)}"></line><text class="chart-axis-label" x="${margin.left - 8}" y="${y(tick) + 3}" text-anchor="end">${percent ? `${(tick * 100).toFixed(0)}%` : tick.toFixed(tick % 1 ? 1 : 0)}</text>`).join('');
  const paths = visibleModels.map((model, index) => {
    const points = model.series.map((row) => `${x(row.date)},${y(Number(row[key] || 0))}`).join(' ');
    const dots = model.series.length <= 90 ? model.series.map((row) => `<circle cx="${x(row.date)}" cy="${y(Number(row[key] || 0))}" r="2.4" fill="${chartColors[index % chartColors.length]}"><title>${esc(model.model_name)} · ${row.date}: ${percent ? `${(Number(row[key] || 0) * 100).toFixed(1)}%` : Number(row[key] || 0)}</title></circle>`).join('') : '';
    return `<polyline fill="none" stroke="${chartColors[index % chartColors.length]}" stroke-width="2.2" stroke-linejoin="round" stroke-linecap="round" points="${points}"></polyline>${dots}`;
  }).join('');
  const labelDates = showEveryDate
    ? dates
    : dates.filter((_, index) => index % Math.max(1, Math.ceil(dates.length / 8)) === 0 || index === dates.length - 1);
  const xLabels = labelDates.map((date) => showEveryDate
    ? `<text class="chart-axis-label chart-date-label" x="${x(date)}" y="${height - margin.bottom + 14}" text-anchor="end" transform="rotate(-48 ${x(date)} ${height - margin.bottom + 14})">${date.slice(5)}</text>`
    : `<text class="chart-axis-label" x="${x(date)}" y="${height - 10}" text-anchor="middle">${date.slice(5)}</text>`
  ).join('');
  const zero = minimum < 0 && maximum > 0 ? `<line class="chart-zero-line" x1="${margin.left}" x2="${width - margin.right}" y1="${y(0)}" y2="${y(0)}"></line>` : '';
  const legend = visibleModels.map((model, index) => `<span><i style="background:${chartColors[index % chartColors.length]}"></i>${esc(model.model_name)}</span>`).join('');
  const isFullRange = dates.length === allDates.length;
  const isMinimumRange = dates.length <= Math.min(7, allDates.length);
  container.innerHTML = `<div class="chart-toolbar"><span class="chart-viewport">${dates[0]} to ${dates.at(-1)} · ${dates.length} of ${allDates.length} days</span><div class="chart-actions"><button type="button" data-chart-action="out" aria-label="Zoom out" ${isFullRange ? 'disabled' : ''}>−</button><button type="button" data-chart-action="reset" ${isFullRange ? 'disabled' : ''}>Reset</button><button type="button" data-chart-action="in" aria-label="Zoom in" ${isMinimumRange ? 'disabled' : ''}>+</button></div></div><div class="chart-stage"><svg viewBox="0 0 ${width} ${height}" role="img" aria-label="${percent ? 'Cumulative ROI' : 'Daily hits'} chart">${grid}${zero}${paths}${xLabels}<line class="chart-crosshair" x1="0" x2="0" y1="${margin.top}" y2="${height - margin.bottom}" hidden></line><rect class="chart-interaction" x="${margin.left}" y="${margin.top}" width="${innerWidth}" height="${innerHeight}" tabindex="0" aria-label="Hover for exact daily values; use mouse wheel to zoom and drag to pan."></rect></svg><div class="chart-tooltip" hidden></div></div><div class="chart-help">Hover for exact values · Mouse wheel or +/− to zoom · Drag to pan</div><div class="chart-legend">${legend}</div>`;

  const svg = container.querySelector('svg');
  const overlay = container.querySelector('.chart-interaction');
  const crosshair = container.querySelector('.chart-crosshair');
  const tooltip = container.querySelector('.chart-tooltip');
  let dragStart = null;
  const pointerRatio = (event) => {
    const bounds = svg.getBoundingClientRect();
    const plotLeft = bounds.left + margin.left / width * bounds.width;
    const plotWidth = innerWidth / width * bounds.width;
    return Math.max(0, Math.min(1, (event.clientX - plotLeft) / plotWidth));
  };
  const showTooltip = (event) => {
    const ratio = pointerRatio(event);
    const index = Math.round(ratio * (dates.length - 1));
    const date = dates[index];
    const xPosition = x(date);
    crosshair.hidden = false;
    crosshair.setAttribute('x1', xPosition);
    crosshair.setAttribute('x2', xPosition);
    const rows = visibleModels.map((model, modelIndex) => {
      const row = model.series.find((item) => item.date === date);
      const value = row ? Number(row[key] || 0) : null;
      const formatted = value === null ? '—' : (percent ? `${(value * 100).toFixed(1)}%` : value.toFixed(value % 1 ? 2 : 0));
      return `<div><span><i style="background:${chartColors[modelIndex % chartColors.length]}"></i>${esc(model.model_name)}</span><strong>${formatted}</strong></div>`;
    }).join('');
    tooltip.innerHTML = `<b>${date}</b>${rows}`;
    tooltip.hidden = false;
    const containerBounds = container.getBoundingClientRect();
    const left = event.clientX - containerBounds.left;
    tooltip.style.left = `${Math.max(8, Math.min(containerBounds.width - 190, left + 14))}px`;
    tooltip.style.top = `${Math.max(42, event.clientY - containerBounds.top - 24)}px`;
  };
  overlay.addEventListener('pointermove', (event) => {
    showTooltip(event);
    if (dragStart) overlay.classList.add('dragging');
  });
  overlay.addEventListener('pointerleave', () => {
    if (!dragStart) {
      tooltip.hidden = true;
      crosshair.hidden = true;
    }
  });
  overlay.addEventListener('wheel', (event) => {
    event.preventDefault();
    changeChartZoom(event.deltaY < 0 ? 0.65 : 1.5, pointerRatio(event));
  }, { passive: false });
  overlay.addEventListener('pointerdown', (event) => {
    dragStart = { x: event.clientX, length: dates.length };
    overlay.setPointerCapture(event.pointerId);
  });
  overlay.addEventListener('pointerup', (event) => {
    if (!dragStart) return;
    const bounds = svg.getBoundingClientRect();
    const pixels = innerWidth / width * bounds.width;
    const offset = Math.round(-(event.clientX - dragStart.x) / pixels * dragStart.length);
    dragStart = null;
    overlay.classList.remove('dragging');
    if (offset) panChart(offset);
  });
  container.querySelectorAll('[data-chart-action]').forEach((button) => button.addEventListener('click', () => {
    const action = button.dataset.chartAction;
    if (action === 'in') changeChartZoom(0.65);
    if (action === 'out') changeChartZoom(1.5);
    if (action === 'reset') {
      chartViewport = { start: 0, end: null };
      renderAnalyticsCharts();
    }
  }));
}

function renderAnalyticsDailyTable(modelId) {
  const model = latestAnalytics?.models.find((item) => item.model_id === modelId);
  if (!model) {
    $('analyticsDailyTable').innerHTML = '<div class="empty"><strong>No model data available</strong></div>';
    return;
  }
  $('analyticsDailyTable').innerHTML = `<table><thead><tr><th>Date</th><th>Forecast Top-3</th><th>Hits</th><th>Paid occurrences</th><th>Stake</th><th>Receipts</th><th>Profit</th><th>Daily ROI</th><th>Cumulative ROI</th></tr></thead><tbody>${model.series.map((row) => {
    const hitNumbers = new Set(row.hit_numbers || []);
    const forecastNumbers = (row.forecast_numbers || []).map((number) => {
      const hit = hitNumbers.has(number);
      return `<span class="${hit ? 'assumption-pick-hit' : 'assumption-pick-miss'}" title="${hit ? 'Hit' : 'Miss'}" aria-label="${esc(number)}: ${hit ? 'hit' : 'miss'}">${esc(number)}</span>`;
    }).join(' ');
    return `<tr><td><strong>${esc(row.date)}</strong></td><td class="assumption-picks">${forecastNumbers || '—'}</td><td>${row.hits}</td><td>${row.paid_occurrences}</td><td>${formatMoney(row.stake)}</td><td>${formatMoney(row.receipts)}</td><td class="${row.profit >= 0 ? 'profit-positive' : 'profit-negative'}">${formatMoney(row.profit)}</td><td>${(Number(row.roi) * 100).toFixed(1)}%</td><td>${(Number(row.cumulative_roi) * 100).toFixed(1)}%</td></tr>`;
  }).join('')}</tbody></table>`;
}

function renderAnalyticsTotals(container, models) {
  container.innerHTML = `<table><thead><tr><th>Model</th><th>Days</th><th>Hit rate</th><th>Total hits</th><th>Mean hits/day</th><th>ROI</th><th>Profit</th><th>Max drawdown</th></tr></thead><tbody>${models.map((model) => `<tr><td><strong>${esc(model.model_name)}</strong></td><td>${model.summary.days}</td><td>${(Number(model.summary.hit_rate) * 100).toFixed(1)}%</td><td>${model.summary.total_hits}</td><td>${Number(model.summary.mean_hits).toFixed(2)}</td><td>${(Number(model.summary.roi) * 100).toFixed(1)}%</td><td class="${model.summary.total_profit >= 0 ? 'profit-positive' : 'profit-negative'}">${formatMoney(model.summary.total_profit)}</td><td>${formatMoney(model.summary.max_drawdown)}</td></tr>`).join('')}</tbody></table>`;
}

function renderAnalytics(analytics) {
  latestAnalytics = analytics;
  chartViewport = { start: 0, end: null };
  const models = analytics.models || [];
  $('analyticsOutput').hidden = false;
  $('downloadAnalytics').hidden = false;
  $('analyticsPeriodLabel').textContent = analytics.period?.start_date
    ? `${analytics.period.start_date} to ${analytics.period.end_date}` : 'No settled dates';
  $('analyticsSummary').innerHTML = models.map((model, index) => `<article class="analytics-summary-card"><div class="label"><span class="model-swatch" style="background:${chartColors[index % chartColors.length]}"></span>${esc(model.model_name)}</div><div class="value">${(Number(model.summary.roi) * 100).toFixed(1)}% ROI</div><div class="muted">${(Number(model.summary.hit_rate) * 100).toFixed(1)}% hit days · ${Number(model.summary.mean_hits).toFixed(2)} hits/day</div></article>`).join('');
  renderAnalyticsCharts();
  renderAnalyticsTotals($('analyticsTable'), models);
  const filter = $('analyticsModelFilter');
  if (filter?.tagName === 'SELECT') {
    filter.disabled = false;
    filter.innerHTML = models.map((model) => `<option value="${esc(model.model_id)}">${esc(model.model_name)}</option>`).join('');
    if (models.length) renderAnalyticsDailyTable(models[0].model_id);
  }
}

function setAnalyticsModeLabels(mode) {
  const confirmed = mode === 'confirmed';
  $('retrospectiveResults').hidden = true;
  $('comparisonSkippedDates').hidden = true;
  $('ledgerActions').hidden = !confirmed;
  $('analyticsPageKicker').textContent = confirmed ? 'CONFIRMED PERFORMANCE' : 'ASSUMPTION BACKTEST';
  $('analyticsPageTitle').textContent = confirmed ? 'Confirmed forecast charts' : 'Assumption charts';
  $('analyticsPageLede').textContent = confirmed
    ? 'Charts show settled Top-3 forecasts confirmed before 18:00 (UTC+7) on the draw date.'
    : 'Charts assume a Top-3 forecast was used on every settled draw date in the selected historical period.';
  $('analyticsPanelTitle').textContent = confirmed ? 'Confirmed forecast journal' : 'Assumption configuration';
  $('analyticsPanelDescription').textContent = confirmed
    ? 'Refresh the selected source to settle saved confirmations whose real draw is now available.'
    : 'Run a historical walk-forward backtest with the same Top-3 rule on every eligible date.';
  $('analyticsModeBadge').textContent = confirmed ? 'User checked · Top-3' : 'Every draw date · Top-3';
  $('analyticsResultsTitle').textContent = confirmed ? 'Prospective results' : 'Assumption results';
  $('analyticsResultsDescription').textContent = confirmed
    ? 'Totals use confirmations made before the draw deadline.'
    : 'Totals assume every settled draw date in the selected period was played.';
  $('analyticsDailyTitle').textContent = confirmed ? 'Confirmation ledger' : 'Daily assumption data';
  $('analyticsDailyDescription').textContent = confirmed
    ? 'Prospective and retrospective entries are labeled separately. Pending dates have no performance impact.'
    : 'Filter a model to inspect the daily walk-forward inputs behind the assumption chart.';
}

function renderEmptyConfirmedAnalytics() {
  latestAnalytics = null;
  chartViewport = { start: 0, end: null };
  $('analyticsOutput').hidden = false;
  $('downloadAnalytics').hidden = true;
  $('retrospectiveResults').hidden = true;
  $('analyticsSummary').innerHTML = '';
  $('analyticsTable').innerHTML = '<div class="empty"><strong>No confirmed forecasts yet</strong><p>Only dates confirmed on the forecast results page will appear here.</p></div>';
  renderConfirmedDailyTable([]);
  renderLineChart('hitsChart', [], 'hits');
  renderLineChart('roiChart', [], 'cumulative_roi', true);
  $('analyticsPeriodLabel').textContent = 'No confirmed dates';
  const filter = $('analyticsModelFilter');
  filter.innerHTML = '<option>All confirmed entries</option>';
  filter.disabled = true;
}

function renderAssumptionAnalytics(analytics) {
  latestAssumptionAnalytics = analytics;
  setAnalyticsModeLabels('assumption');
  renderAnalytics(analytics);
  const skipped = analytics.skipped_dates || [];
  $('comparisonSkippedDates').hidden = !skipped.length;
  $('comparisonSkippedList').innerHTML = skipped.length
    ? `<div class="table-wrap"><table><thead><tr><th>Target date</th><th>Models without an eligible result</th></tr></thead><tbody>${skipped.map((row) => `<tr><td>${esc(row.date)}</td><td>${row.models.map((id) => esc(labels[id] || id)).join(', ')}</td></tr>`).join('')}</tbody></table></div>`
    : '';
  $('analyticsModelFilter').disabled = false;
  $('downloadAnalytics').hidden = false;
}

async function runAssumptionAnalytics() {
  const status = $('analyticsStatus');
  const button = $('runAnalytics');
  const modeSelect = $('analyticsMode');
  const selectedModels = [...document.querySelectorAll('input[name="analyticsModel"]:checked')].map((input) => input.value);
  const start = $('analyticsStart').value;
  const end = $('analyticsEnd').value;
  const sourceId = selectedSourceId;
  const revision = sourceRevision;
  const topK = Number($('analyticsTopK').value);
  if (!selectedModels.length) throw new Error('Select at least one model.');
  if (!start || !end) throw new Error('Choose a start and end date.');
  if (start >= end) throw new Error('End date must be after the start date.');
  const days = inclusiveDays(start, end);
  if (days > MAX_QUERY_RANGE_DAYS) {
    throw new Error(`Assumption chart ranges may contain at most ${MAX_QUERY_RANGE_DAYS} calendar days.`);
  }
  const source = selectedSource();
  if (source?.first_date && start < source.first_date) throw new Error(`The selected source starts on ${source.first_date}.`);
  if (source?.last_date && end > source.last_date) throw new Error(`Settled chart data ends on ${source.last_date}.`);
  if (topK !== 3) throw new Error('Assumption research is fixed to Top-3.');
  status.classList.remove('error');
  button.disabled = true;
  modeSelect.disabled = true;
  setConnection('Computing');
  const envelopes = [];
  try {
    for (let index = 0; index < selectedModels.length; index += 1) {
      const model = selectedModels[index];
      status.textContent = `Running ${labels[model] || model} (${index + 1} of ${selectedModels.length})...`;
      let payload;
      if (['poisson_prize_90d', 'plain_frequency_90d', 'factored_eb'].includes(model)) {
        payload = await fetchModelRange({
          source: sourceId, model, top_k: 3, test_days: 90,
          target_date: start, target_end_date: end, source_revision: revision,
        }, (batch, total) => {
          status.textContent = `Running ${labels[model]} · batch ${batch} of ${total}...`;
        });
      } else {
        payload = await postForecast({
          source: sourceId, model, top_k: 3, test_days: Math.max(30, days),
          target_date: addDays(end, 1), target_end_date: null,
          source_revision: revision,
        });
      }
      envelopes.push(payload.analytics);
    }
    const analytics = mergeAnalytics(envelopes, selectedModels);
    const missing = selectedModels.filter((modelId) => !analytics.models.some((model) => model.model_id === modelId));
    if (missing.length) throw new Error(`No settled chart data returned for: ${missing.map((id) => labels[id] || id).join(', ')}.`);
    const modelDates = analytics.models.map((model) => new Set(model.series.map((row) => row.date)));
    const dates = [...modelDates[0]].filter((date) => date >= start && date <= end
      && modelDates.every((set) => set.has(date))).sort();
    if (!dates.length) throw new Error('The selected models have no eligible dates in common for this period.');
    if (selectedSourceId !== sourceId) throw new Error('The chart source changed. Run the chart again for the selected source.');
    const commonDates = new Set(dates);
    const skipped = [];
    for (let day = start; day <= end; day = addDays(day, 1)) {
      const absent = analytics.models.filter((model, index) => !modelDates[index].has(day))
        .map((model) => model.model_id);
      if (absent.length) skipped.push({ date: day, models: absent });
    }
    analytics.skipped_dates = skipped;
    analytics.models = analytics.models.map((model) => summarizeSeries({
      ...model, series: model.series.filter((row) => commonDates.has(row.date)),
    }));
    analytics.period = { start_date: dates[0], end_date: dates.at(-1) };
    renderAssumptionAnalytics(analytics);
    runs.unshift({
      date: new Date().toLocaleString(), model: 'analytics', target: `${start} to ${end}`,
      numbers: `${selectedModels.length} Top-3 assumption chart`, source: source?.label || selectedSourceId,
    });
    runs = runs.slice(0, 20);
    renderHistory();
    status.textContent = `Scored ${dates.length} common draw dates out of ${days} calendar days; ${skipped.length} skipped dates listed below.`;
    setConnection('API ready');
    return analytics;
  } finally {
    button.disabled = false;
    modeSelect.disabled = false;
  }
}

async function syncAnalyticsMode({ refresh = false } = {}) {
  const mode = currentAnalyticsMode();
  const confirmed = mode === 'confirmed';
  setAnalyticsModeLabels(mode);
  $('confirmedAnalyticsControls').hidden = !confirmed;
  $('assumptionAnalyticsControls').hidden = confirmed;
  $('runAnalytics').textContent = confirmed ? 'Refresh confirmed results' : 'Run assumption chart';
  $('analyticsStatus').classList.remove('error');
  if (confirmed) {
    if (latestConfirmedPayload) {
      renderConfirmedAnalytics(latestConfirmedPayload);
      const analytics = latestConfirmedPayload.analytics;
      $('analyticsStatus').textContent = `${analytics.settled_count} settled · ${analytics.pending_count} pending · ${analytics.confirmed_count} confirmed.`;
    } else {
      renderEmptyConfirmedAnalytics();
      $('analyticsStatus').textContent = 'Run and confirm a prospective Top-3 forecast to begin the journal.';
    }
    if (refresh) await refreshConfirmedAnalytics();
    return;
  }
  if (latestAssumptionAnalytics) {
    renderAssumptionAnalytics(latestAssumptionAnalytics);
    const modelCount = latestAssumptionAnalytics.models.length;
    $('analyticsStatus').textContent = `Showing the saved Top-3 assumption result for ${modelCount} model${modelCount === 1 ? '' : 's'}.`;
  } else {
    latestAnalytics = null;
    chartViewport = { start: 0, end: null };
    $('analyticsOutput').hidden = true;
    $('downloadAnalytics').hidden = true;
    $('analyticsStatus').textContent = 'Choose a period and model, then run the Top-3 assumption chart.';
  }
}

function syncLedgerActions() {
  const records = loadConfirmedForecasts();
  const available = new Set(records.map((record) => record.confirmation_id));
  for (const id of selectedConfirmationIds) if (!available.has(id)) selectedConfirmationIds.delete(id);
  $('ledgerSelectionCount').textContent = `${selectedConfirmationIds.size} selected`;
  $('removeSelectedConfirmations').disabled = selectedConfirmationIds.size === 0;
  $('removeAllConfirmations').disabled = records.length === 0;
  const boxes = [...$('analyticsDailyTable').querySelectorAll('input[data-confirmation-id]')];
  const all = $('selectAllConfirmations');
  if (all) {
    all.checked = boxes.length > 0 && boxes.every((box) => box.checked);
    all.indeterminate = boxes.some((box) => box.checked) && !all.checked;
  }
}

function renderConfirmedDailyTable(records) {
  if (!records.length) {
    $('analyticsDailyTable').innerHTML = '<div class="empty"><strong>No confirmed forecasts yet</strong><p>Run a single-date Top-3 forecast and confirm it on the results page.</p></div>';
    syncLedgerActions();
    return;
  }
  $('analyticsDailyTable').innerHTML = `<table><thead><tr><th><input class="ledger-select" id="selectAllConfirmations" type="checkbox" aria-label="Select all confirmations"></th><th>Target date</th><th>Model</th><th>Confirmed at (UTC)</th><th>Entry type</th><th>Status</th><th>Confirmed Top-3</th><th>Actual matches</th><th>Hits</th><th>Paid occurrences</th><th>Stake</th><th>Receipts</th><th>Profit</th><th>Daily ROI</th></tr></thead><tbody>${records.map((row) => {
    const settled = row.status === 'settled';
    const matches = settled && row.matching_numbers.length
      ? row.matching_numbers.map((item) => `${item.number}x${item.count}`).join(' · ') : '—';
    const roi = settled && row.stake ? `${(Number(row.profit) / Number(row.stake) * 100).toFixed(1)}%` : '—';
    return `<tr><td><input class="ledger-select" type="checkbox" data-confirmation-id="${esc(row.confirmation_id)}" aria-label="Select ${esc(labels[row.model_id] || row.model_id)} confirmation for ${esc(row.target_date)}" ${selectedConfirmationIds.has(row.confirmation_id) ? 'checked' : ''}></td><td><strong>${esc(row.target_date)}</strong></td><td>${esc(labels[row.model_id] || row.model_id)}</td><td>${esc(row.confirmed_at_utc)}</td><td>${esc(row.confirmation_kind || 'prospective')}</td><td>${esc(row.status)}</td><td>${row.numbers.map((number) => esc(number)).join(' · ')}</td><td>${esc(matches)}</td><td>${settled ? row.hits : '—'}</td><td>${settled ? row.paid_occurrences : '—'}</td><td>${settled ? formatMoney(row.stake) : '—'}</td><td>${settled ? formatMoney(row.receipts) : '—'}</td><td class="${settled ? (row.profit >= 0 ? 'profit-positive' : 'profit-negative') : ''}">${settled ? formatMoney(row.profit) : '—'}</td><td>${roi}</td></tr>`;
  }).join('')}</tbody></table>`;
  $('analyticsDailyTable').querySelectorAll('input[data-confirmation-id]').forEach((box) => box.addEventListener('change', () => {
    if (box.checked) selectedConfirmationIds.add(box.dataset.confirmationId);
    else selectedConfirmationIds.delete(box.dataset.confirmationId);
    syncLedgerActions();
  }));
  $('selectAllConfirmations').addEventListener('change', (event) => {
    $('analyticsDailyTable').querySelectorAll('input[data-confirmation-id]').forEach((box) => {
      box.checked = event.target.checked;
      if (box.checked) selectedConfirmationIds.add(box.dataset.confirmationId);
      else selectedConfirmationIds.delete(box.dataset.confirmationId);
    });
    syncLedgerActions();
  });
  syncLedgerActions();
}

async function removeConfirmations(all = false) {
  const records = loadConfirmedForecasts();
  const ids = all ? new Set(records.map((record) => record.confirmation_id)) : new Set(selectedConfirmationIds);
  if (!ids.size) return;
  const label = all ? `all ${ids.size} confirmation${ids.size === 1 ? '' : 's'}` : `${ids.size} selected confirmation${ids.size === 1 ? '' : 's'}`;
  if (!confirm(`Remove ${label} from this browser? This cannot be undone in the app.`)) return;
  storeConfirmedForecasts(records.filter((record) => !ids.has(record.confirmation_id)));
  selectedConfirmationIds.clear();
  try {
    await refreshConfirmedAnalytics({ quiet: true });
    $('analyticsStatus').textContent = `Removed ${label} from this browser. Charts now use the remaining confirmations.`;
  } catch (error) {
    const remainingRows = (latestConfirmedPayload?.records || []).filter((row) => !ids.has(row.confirmation_id));
    renderEmptyConfirmedAnalytics();
    renderConfirmedDailyTable(remainingRows);
    $('analyticsTable').innerHTML = '<div class="empty"><strong>Remaining confirmations need a refresh</strong><p>Use Refresh confirmed results to calculate the charts again.</p></div>';
    $('analyticsStatus').textContent = `Removed ${label}. Could not refresh remaining results: ${error.message}`;
    $('analyticsStatus').classList.add('error');
  }
}

function renderConfirmedAnalytics(payload) {
  latestConfirmedPayload = payload;
  setAnalyticsModeLabels('confirmed');
  renderAnalytics(payload.analytics);
  const analytics = payload.analytics;
  const retrospectiveModels = payload.retrospective_analytics?.models || [];
  $('retrospectiveResults').hidden = !retrospectiveModels.length;
  renderAnalyticsTotals($('retrospectiveTable'), retrospectiveModels);
  const modelCards = $('analyticsSummary').innerHTML;
  $('analyticsSummary').innerHTML = `<article class="analytics-summary-card"><div class="label">Confirmed entries</div><div class="value">${analytics.confirmed_count}</div><div class="muted">${analytics.retrospective_count || 0} retrospective</div></article><article class="analytics-summary-card"><div class="label">Settled prospective</div><div class="value">${analytics.prospective_settled_count}</div><div class="muted">Included in the charts</div></article><article class="analytics-summary-card"><div class="label">Settled retrospective</div><div class="value">${analytics.retrospective_settled_count || 0}</div><div class="muted">Separate performance table below</div></article><article class="analytics-summary-card"><div class="label">Pending</div><div class="value">${analytics.pending_count}</div><div class="muted">No stake or result yet</div></article>${modelCards}`;
  if (!(analytics.models || []).length) {
    $('analyticsTable').innerHTML = '<div class="empty"><strong>No settled prospective dates</strong><p>Pre-deadline confirmations appear here once their draws are available.</p></div>';
  }
  $('analyticsPeriodLabel').textContent = analytics.period?.start_date
    ? `${analytics.period.start_date} to ${analytics.period.end_date}` : 'No settled dates';
  const filter = $('analyticsModelFilter');
  filter.innerHTML = '<option>All confirmed entries</option>';
  filter.disabled = true;
  renderConfirmedDailyTable(payload.records || []);
  $('downloadAnalytics').hidden = !(payload.records || []).length;
}

async function refreshConfirmedAnalytics({ quiet = false } = {}) {
  const status = $('analyticsStatus');
  const button = $('runAnalytics');
  const forecasts = loadConfirmedForecasts().filter((record) => record.source === selectedSourceId);
  const active = currentAnalyticsMode() === 'confirmed';
  if (active) status.classList.remove('error');
  if (!forecasts.length) {
    latestConfirmedPayload = null;
    if (active) {
      renderEmptyConfirmedAnalytics();
      status.textContent = 'Run and confirm a single-date Top-3 forecast to begin the ledger.';
    }
    return null;
  }
  if (active && button) button.disabled = true;
  if (active && !quiet) setConnection('Settling confirmations');
  if (active) status.textContent = 'Checking confirmed forecasts against the selected source...';
  try {
    const payload = await postJson('/api/confirmed/settle', { source: selectedSourceId, forecasts });
    latestConfirmedPayload = payload;
    if (currentAnalyticsMode() === 'confirmed') {
      renderConfirmedAnalytics(payload);
      status.textContent = `${payload.analytics.settled_count} settled · ${payload.analytics.pending_count} pending · ${payload.analytics.confirmed_count} confirmed.`;
      if (!quiet) setConnection('API ready');
    }
    return payload;
  } finally {
    if (button) button.disabled = false;
  }
}

function downloadCsv(payload) {
  const rows = [['Target date', 'Model', 'Rank', 'Number', 'Score', 'Training start', 'Training end']];
  const items = Array.isArray(payload.results) ? payload.results : [payload];
  items.forEach((item) => Object.entries(item.forecasts || {}).forEach(([model, values]) => values.forEach((entry, index) => {
    rows.push([item.target_date, model, index + 1, entry.number, entry.score, item.training_start_date || '', item.training_end_date || '']);
  })));
  const csv = rows.map((row) => row.map((value) => `"${String(value).replaceAll('"', '""')}"`).join(',')).join('\n');
  const link = document.createElement('a');
  link.href = URL.createObjectURL(new Blob([csv], { type: 'text/csv' }));
  const stamp = payload.target_date || `${payload.target_start_date}_${payload.target_end_date}` || 'export';
  link.download = `forecast_${stamp}.csv`;
  link.click();
  URL.revokeObjectURL(link.href);
}

function downloadAnalyticsCsv() {
  let rows;
  let filename;
  if (currentAnalyticsMode() === 'confirmed') {
    if (!latestConfirmedPayload) return;
    const headers = ['confirmation_id', 'confirmed_at_utc', 'confirmation_kind', 'model_id', 'target_date', 'data_through_date', 'status', 'numbers', 'matching_numbers', 'hits', 'paid_occurrences', 'stake', 'receipts', 'profit', 'roi'];
    rows = [headers, ...latestConfirmedPayload.records.map((record) => headers.map((header) => {
      if (header === 'numbers') return record.numbers.join(' ');
      if (header === 'matching_numbers') return (record.matching_numbers || []).map((item) => `${item.number}x${item.count}`).join(' ');
      if (header === 'roi') return record.status === 'settled' && record.stake ? record.profit / record.stake : '';
      return record[header] ?? '';
    }))];
    filename = 'xsmb_confirmed_top3_forecasts.csv';
  } else {
    if (!latestAssumptionAnalytics) return;
    const headers = ['schema_version', 'model_id', 'model_name', 'date', 'forecast_numbers', 'hits', 'hit', 'precision_at_k', 'recall_at_k', 'selections', 'paid_occurrences', 'stake', 'receipts', 'profit', 'roi', 'cumulative_profit', 'cumulative_roi', 'drawdown'];
    rows = [headers];
    latestAssumptionAnalytics.models.forEach((model) => model.series.forEach((row) => {
      rows.push(headers.map((header) => {
        if (header === 'schema_version') return latestAssumptionAnalytics.schema_version;
        if (header === 'model_id') return model.model_id;
        if (header === 'model_name') return model.model_name;
        if (header === 'forecast_numbers') return (row.forecast_numbers || []).join(' ');
        return row[header];
      }));
    }));
    const period = latestAssumptionAnalytics.period;
    filename = `xsmb_assumption_top3_${period.start_date}_${period.end_date}.csv`;
  }
  const csv = rows.map((row) => row.map((value) => `"${String(value ?? '').replaceAll('"', '""')}"`).join(',')).join('\n');
  const link = document.createElement('a');
  link.href = URL.createObjectURL(new Blob([csv], { type: 'text/csv' }));
  link.download = filename;
  link.click();
  URL.revokeObjectURL(link.href);
}

document.querySelectorAll('[data-view]').forEach((button) => button.addEventListener('click', () => {
  setPage(button.dataset.view);
  if (button.dataset.view === 'analytics') loadSources().then(() => syncAnalyticsMode()).catch((error) => {
    $('analyticsStatus').textContent = error.message;
    $('analyticsStatus').classList.add('error');
  });
}));
document.querySelectorAll('[data-go]').forEach((button) => button.addEventListener('click', () => setPage(button.dataset.go)));
$('target').addEventListener('input', () => updateRangeLimits('target', 'targetEnd'));
$('setupTarget').addEventListener('input', () => updateRangeLimits('setupTarget', 'setupTargetEnd'));
['source', 'setupSource', 'analyticsSource'].forEach((id) => $(id).addEventListener('change', (event) => {
  const source = sourceData.find((item) => item.id === event.target.value);
  if (source) updateSource(source);
  if (id === 'analyticsSource') {
    loadSources().then(() => syncAnalyticsMode()).catch((error) => {
      $('analyticsStatus').textContent = error.message;
      $('analyticsStatus').classList.add('error');
    });
    return;
  }
  if (currentAnalyticsMode() === 'confirmed') refreshConfirmedAnalytics({ quiet: true }).catch(() => {});
}));
['model', 'setupModel'].forEach((id) => $(id).addEventListener('change', (event) => {
  syncRangeControls();
}));
$('reset').addEventListener('click', () => {
  $('model').value = 'plain_frequency_90d';
  $('setupModel').value = 'plain_frequency_90d';
  $('topk').value = '3';
  $('days').value = '90';
  $('targetEnd').value = '';
  syncRangeControls();
  if (selectedSource()) updateSource(selectedSource());
  $('status').textContent = 'Form reset.';
});
$('historyFilter').addEventListener('change', renderHistory);
$('analyticsMode').addEventListener('change', () => {
  syncAnalyticsMode({ refresh: true }).catch((error) => {
    $('analyticsStatus').textContent = error.message;
    $('analyticsStatus').classList.add('error');
  });
});
$('analyticsPeriod').addEventListener('change', updateAnalyticsDates);
$('analyticsStart').addEventListener('input', updateAnalyticsEndLimits);
$('analyticsModelFilter').addEventListener('change', (event) => {
  if (currentAnalyticsMode() === 'assumption') renderAnalyticsDailyTable(event.target.value);
});
$('addConfirmation').addEventListener('click', openAddConfirmationDialog);
$('closeAddConfirmation').addEventListener('click', () => $('addConfirmationDialog').close());
$('cancelAddConfirmation').addEventListener('click', () => $('addConfirmationDialog').close());
$('addConfirmationForm').addEventListener('submit', saveDateConfirmation);
$('removeSelectedConfirmations').addEventListener('click', () => removeConfirmations());
$('removeAllConfirmations').addEventListener('click', () => removeConfirmations(true));
$('downloadAnalytics').addEventListener('click', downloadAnalyticsCsv);
$('refreshSource').addEventListener('click', () => {
  refreshSelectedSource().catch(() => {});
});
syncRangeControls();

$('form').addEventListener('submit', async (event) => {
  event.preventDefault();
  try { await runForecast(getBody(), 'status'); }
  catch (error) {
    $('resultCards').innerHTML = `<div class="error-box"><strong>Forecast could not be completed.</strong><br>${esc(error.message)}</div>`;
  }
});
$('setupForm').addEventListener('submit', async (event) => {
  event.preventDefault();
  $('model').value = $('setupModel').value;
  $('target').value = $('setupTarget').value;
  $('targetEnd').value = $('setupTargetEnd').value;
  $('topk').value = $('setupTopk').value;
  $('days').value = $('setupDays').value;
  syncRangeControls();
  try { await runForecast(getBody(), 'setupStatus'); }
  catch (error) {
    $('setupStatus').textContent = error.message;
    $('setupStatus').classList.add('error');
  }
});
$('analyticsForm').addEventListener('submit', async (event) => {
  event.preventDefault();
  try {
    if (currentAnalyticsMode() === 'confirmed') await refreshConfirmedAnalytics();
    else await runAssumptionAnalytics();
  }
  catch (error) {
    $('analyticsStatus').textContent = error.message;
    $('analyticsStatus').classList.add('error');
    setConnection('Needs attention', true);
  }
});
syncAnalyticsMode();
loadSources().catch((error) => {
  $('status').textContent = error.message;
  $('status').classList.add('error');
  setConnection('Offline', true);
  $('dataStatus').textContent = error.message;
});
