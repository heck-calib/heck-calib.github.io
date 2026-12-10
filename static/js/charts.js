// Native, hoverable SVG charts for the analysis figures. Data: static/data/charts.json.
// Every chart has a legend (or a single series), a crosshair or per-bar tooltip, keyboard
// access, and the same numbers in a table that only screen readers see.
(function () {
  'use strict';

  const SVG_NS = 'http://www.w3.org/2000/svg';
  // Method colors: the paper's hues, stepped to pass contrast and colorblind checks on white.
  const COLORS = {
    checkerboard: '#c2802a',
    structured: '#2f9a6a',
    heck: '#995bc6',
    mean: '#995bc6',
    droid: '#9d7bc4',
    robokeygen: '#9d7bc4',
    variant: '#d3bdea',
  };
  const DASH = { checkerboard: '1 4', structured: '6 4', droid: '6 4', robokeygen: '1 4' };
  const INK = '#393939';
  const INK_2 = '#666';
  const GRID = '#e6e6e6';

  function el(tag, attrs, parent) {
    const node = document.createElementNS(SVG_NS, tag);
    Object.entries(attrs || {}).forEach(([k, v]) => node.setAttribute(k, v));
    if (parent) parent.appendChild(node);
    return node;
  }
  function text(parent, x, y, str, attrs) {
    const t = el('text', Object.assign({ x, y, fill: INK, 'font-size': 12 }, attrs || {}), parent);
    t.textContent = str;
    return t;
  }
  function html(tag, cls, parent, str) {
    const node = document.createElement(tag);
    if (cls) node.className = cls;
    if (str !== undefined) node.textContent = str;
    if (parent) parent.appendChild(node);
    return node;
  }

  // Header row above a chart: title and legend. The numbers also go in a screen-reader-only table.
  function frame(container, title, legendItems, tableRows) {
    container.innerHTML = '';
    const head = html('div', 'chart-head', container);
    html('div', 'chart-title', head, title);
    const legend = html('div', 'chart-legend', head);
    legendItems.forEach((item) => {
      const entry = html('span', 'chart-legend-item', legend);
      const key = html('span', 'chart-key chart-key-' + item.kind, entry);
      key.style.setProperty('--key-color', item.color);
      if (item.dash) key.classList.add('is-dashed');
      if (item.dot) key.classList.add('is-dotted');
      html('span', '', entry, item.name);
    });
    const plot = html('div', 'chart-plot', container);
    const table = html('table', 'chart-table sr-only', container);
    tableRows.forEach((row, i) => {
      const tr = html('tr', '', table);
      row.forEach((cell) => html(i === 0 ? 'th' : 'td', '', tr, cell));
    });
    return plot;
  }

  function tooltip(plot) {
    const tip = html('div', 'chart-tip', plot);
    tip.hidden = true;
    return {
      show(x, y, heading, rows) {
        tip.innerHTML = '';
        html('div', 'chart-tip-head', tip, heading);
        rows.forEach((r) => {
          const row = html('div', 'chart-tip-row', tip);
          const key = html('span', 'chart-tip-key', row);
          key.style.setProperty('--key-color', r.color);
          if (r.dash) key.classList.add(r.dash === 'dot' ? 'is-dotted' : 'is-dashed');
          html('strong', '', row, r.value);
          html('span', 'chart-tip-name', row, r.name);
        });
        tip.hidden = false;
        const pw = plot.clientWidth;
        const tw = tip.offsetWidth;
        const left = x + 14 + tw > pw ? x - 14 - tw : x + 14;
        tip.style.left = Math.max(0, left) + 'px';
        tip.style.top = Math.max(0, y - 10) + 'px';
      },
      hide() { tip.hidden = true; },
    };
  }

  function linearScale(d0, d1, r0, r1) {
    return (v) => r0 + ((v - d0) / (d1 - d0)) * (r1 - r0);
  }

  // Line chart with a snapping crosshair. Values above yMax are drawn as a triangle on the top
  // edge with their value printed beside it (the axis stays readable for the low curves).
  function lineChart(container, cfg) {
    const legendItems = cfg.series.map((s) => ({
      kind: 'line', name: s.name, color: COLORS[s.key], dash: !!DASH[s.key] && DASH[s.key][0] !== '1', dot: DASH[s.key] && DASH[s.key][0] === '1',
    }));
    const rows = [[cfg.xName].concat(cfg.series.map((s) => s.name))].concat(
      cfg.xs.map((x, i) => [cfg.xFormat(x)].concat(cfg.series.map((s) => (s.values[i] == null ? '—' : cfg.yFormat(s.values[i]))))));
    const plot = frame(container, cfg.title, legendItems, rows);
    const tip = tooltip(plot);

    function draw() {
      plot.querySelectorAll('svg').forEach((n) => n.remove());
      const W = Math.max(280, plot.clientWidth);
      const H = cfg.height || 280;
      const m = { top: 22, right: 46, bottom: 44, left: 52 };
      const svg = el('svg', { width: W, height: H, viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': cfg.title });
      plot.insertBefore(svg, plot.firstChild);
      const xPos = cfg.log
        ? ((s) => (v) => s(Math.log10(v)))(linearScale(Math.log10(cfg.xs[0]), Math.log10(cfg.xs[cfg.xs.length - 1]), m.left + 16, W - m.right))
        : linearScale(cfg.xs[0], cfg.xs[cfg.xs.length - 1], m.left + 16, W - m.right);
      const y = linearScale(cfg.yMin, cfg.yMax, H - m.bottom, m.top);

      if (cfg.shadeFirst) {
        const x0 = xPos(cfg.xs[0]); const half = (xPos(cfg.xs[1]) - x0) / 2;
        el('rect', { x: x0 - half, y: m.top, width: 2 * half, height: H - m.bottom - m.top, fill: '#f4f4f4' }, svg);
        const t = text(svg, 0, 0, cfg.shadeFirst, { fill: INK_2, 'font-size': 11, 'text-anchor': 'middle',
          transform: `translate(${x0 + 4},${(m.top + H - m.bottom) / 2}) rotate(-90)` });
        t.setAttribute('dominant-baseline', 'middle');
      }
      cfg.yTicks.forEach((v) => {
        el('line', { x1: m.left, x2: W - m.right + 10, y1: y(v), y2: y(v), stroke: GRID, 'stroke-width': 1 }, svg);
        text(svg, m.left - 8, y(v) + 4, cfg.yTickFormat(v), { 'text-anchor': 'end', fill: INK_2, 'font-size': 11 });
      });
      cfg.xs.forEach((v) => text(svg, xPos(v), H - m.bottom + 18, cfg.xFormat(v), { 'text-anchor': 'middle', fill: INK_2, 'font-size': 11 }));
      text(svg, (m.left + W - m.right) / 2, H - 6, cfg.xLabel, { 'text-anchor': 'middle', fill: INK_2, 'font-size': 12 });
      text(svg, 0, 0, cfg.yLabel, { 'text-anchor': 'middle', fill: INK_2, 'font-size': 12,
        transform: `translate(14,${(m.top + H - m.bottom) / 2}) rotate(-90)` });

      const cross = el('line', { y1: m.top, y2: H - m.bottom, stroke: '#9a9a9a', 'stroke-width': 1, visibility: 'hidden' }, svg);
      cfg.series.forEach((s) => {
        const color = COLORS[s.key];
        const emph = s.key === 'heck' || s.key === 'mean';
        let path = ''; let pen = false;
        s.values.forEach((v, i) => {
          if (v == null || v > cfg.yMax) { pen = false; return; }
          path += `${pen ? 'L' : 'M'}${xPos(cfg.xs[i])},${y(v)}`; pen = true;
        });
        el('path', { d: path, fill: 'none', stroke: color, 'stroke-width': emph ? 2.5 : 2,
          'stroke-linejoin': 'round', 'stroke-linecap': 'round', 'stroke-dasharray': DASH[s.key] || 'none' }, svg);
        s.values.forEach((v, i) => {
          if (v == null) return;
          const cx = xPos(cfg.xs[i]);
          if (v > cfg.yMax) {
            const ty = m.top - 2;
            el('path', { d: `M${cx - 5},${ty + 8}L${cx + 5},${ty + 8}L${cx},${ty}Z`, fill: color, stroke: '#fff', 'stroke-width': 2, 'paint-order': 'stroke' }, svg);
            text(svg, cx, ty + 22, cfg.yFormat(v), { 'text-anchor': 'middle', 'font-size': 11 });
          } else if (emph) {
            el('circle', { cx, cy: y(v), r: 4, fill: color, stroke: '#fff', 'stroke-width': 2 }, svg);
          }
        });
        const last = s.values.length - 1;
        if (s.values[last] != null && s.values[last] <= cfg.yMax) {
          text(svg, xPos(cfg.xs[last]) + 9, y(s.values[last]) + 4, cfg.yFormat(s.values[last]),
            { 'font-size': 12, 'font-weight': emph ? 700 : 400 });
        }
      });
      // Avoid end-label collisions: nudge labels that sit closer than 13 px.
      const ends = Array.from(svg.querySelectorAll('text')).filter((t) => +t.getAttribute('x') > W - m.right);
      ends.sort((a, b) => a.getAttribute('y') - b.getAttribute('y'));
      for (let i = 1; i < ends.length; i += 1) {
        const prev = +ends[i - 1].getAttribute('y');
        if (+ends[i].getAttribute('y') - prev < 13) ends[i].setAttribute('y', prev + 13);
      }

      const hit = el('rect', { x: m.left, y: m.top, width: W - m.left - m.right + 20, height: H - m.top - m.bottom, fill: 'transparent', tabindex: 0 }, svg);
      hit.style.outline = 'none';
      let current = -1;
      const showAt = (i) => {
        current = i;
        const cx = xPos(cfg.xs[i]);
        cross.setAttribute('x1', cx); cross.setAttribute('x2', cx); cross.setAttribute('visibility', 'visible');
        const items = cfg.series.map((s) => ({
          name: s.name, color: COLORS[s.key], dash: DASH[s.key] ? (DASH[s.key][0] === '1' ? 'dot' : 'dash') : false,
          value: s.values[i] == null ? (cfg.nullText || '—') : cfg.yFormat(s.values[i]) + (cfg.unit || ''),
        })).reverse();
        tip.show(cx, m.top + 8, cfg.xName + ' ' + cfg.xFormat(cfg.xs[i]), items);
      };
      const nearest = (px) => {
        let best = 0;
        cfg.xs.forEach((v, i) => { if (Math.abs(xPos(v) - px) < Math.abs(xPos(cfg.xs[best]) - px)) best = i; });
        return best;
      };
      hit.addEventListener('pointermove', (e) => showAt(nearest(e.clientX - svg.getBoundingClientRect().left)));
      hit.addEventListener('pointerleave', () => { cross.setAttribute('visibility', 'hidden'); tip.hide(); });
      hit.addEventListener('focus', () => showAt(Math.max(0, current)));
      hit.addEventListener('blur', () => { cross.setAttribute('visibility', 'hidden'); tip.hide(); });
      hit.addEventListener('keydown', (e) => {
        if (e.key !== 'ArrowLeft' && e.key !== 'ArrowRight') return;
        e.preventDefault();
        showAt(Math.min(cfg.xs.length - 1, Math.max(0, current + (e.key === 'ArrowLeft' ? -1 : 1))));
      });
    }
    draw();
    new ResizeObserver(() => draw()).observe(plot);
  }

  // Column chart with value labels on the caps and a per-bar tooltip.
  function barChart(container, cfg) {
    const hasErr = cfg.bars.some((b) => b.error != null);
    const rows = [['Variant', cfg.valueName]].concat(cfg.bars.map((b) => [b.name, cfg.format(b.value) + (b.error != null ? ' ± ' + cfg.format(b.error) : '')]));
    const plot = frame(container, cfg.title, [], rows);
    const tip = tooltip(plot);
    function draw() {
      plot.querySelectorAll('svg').forEach((n) => n.remove());
      const W = Math.max(260, plot.clientWidth);
      const H = cfg.height || 280;
      const m = { top: 22, right: 12, bottom: 44, left: 52 };
      const svg = el('svg', { width: W, height: H, viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': cfg.title });
      plot.insertBefore(svg, plot.firstChild);
      const y = linearScale(cfg.yMin, cfg.yMax, H - m.bottom, m.top);
      cfg.yTicks.forEach((v) => {
        el('line', { x1: m.left, x2: W - m.right, y1: y(v), y2: y(v), stroke: GRID, 'stroke-width': 1 }, svg);
        text(svg, m.left - 8, y(v) + 4, cfg.yTickFormat(v), { 'text-anchor': 'end', fill: INK_2, 'font-size': 11 });
      });
      text(svg, 0, 0, cfg.yLabel, { 'text-anchor': 'middle', fill: INK_2, 'font-size': 12,
        transform: `translate(14,${(m.top + H - m.bottom) / 2}) rotate(-90)` });
      const band = (W - m.left - m.right) / cfg.bars.length;
      const bw = Math.min(28, band * 0.5);
      cfg.bars.forEach((b, i) => {
        const cx = m.left + band * (i + 0.5);
        const top = y(b.value); const base = y(cfg.yMin); const r = 4;
        const color = b.ours ? COLORS.heck : COLORS.variant;
        el('path', { d: `M${cx - bw / 2},${base}V${top + r}Q${cx - bw / 2},${top} ${cx - bw / 2 + r},${top}H${cx + bw / 2 - r}Q${cx + bw / 2},${top} ${cx + bw / 2},${top + r}V${base}Z`, fill: color }, svg);
        if (hasErr && b.error != null) {
          el('path', { d: `M${cx},${y(b.value - b.error)}V${y(b.value + b.error)}M${cx - 5},${y(b.value + b.error)}H${cx + 5}M${cx - 5},${y(b.value - b.error)}H${cx + 5}`, stroke: INK, 'stroke-width': 1.2, fill: 'none' }, svg);
        }
        const labelY = hasErr && b.error != null ? y(b.value + b.error) - 6 : top - 6;
        text(svg, cx, labelY, cfg.format(b.value), { 'text-anchor': 'middle', 'font-size': 12, 'font-weight': b.ours ? 700 : 400 });
        b.name.split(' ').reduce((lines, w) => { const l = lines[lines.length - 1]; if (l && (l + ' ' + w).length <= 10) lines[lines.length - 1] = l + ' ' + w; else lines.push(w); return lines; }, [])
          .forEach((line, k) => text(svg, cx, H - m.bottom + 16 + k * 13, line, { 'text-anchor': 'middle', fill: b.ours ? INK : INK_2, 'font-size': 11, 'font-weight': b.ours ? 700 : 400 }));
        const hit = el('rect', { x: cx - band / 2 + 2, y: m.top, width: band - 4, height: H - m.top - m.bottom, fill: 'transparent', tabindex: 0 }, svg);
        hit.style.outline = 'none';
        const show = () => tip.show(cx, top, b.name, [{ name: cfg.valueName, color, value: cfg.format(b.value) + cfg.unit + (b.error != null ? ' ± ' + cfg.format(b.error) : '') }]);
        hit.addEventListener('pointermove', show);
        hit.addEventListener('focus', show);
        hit.addEventListener('pointerleave', () => tip.hide());
        hit.addEventListener('blur', () => tip.hide());
      });
    }
    draw();
    new ResizeObserver(() => draw()).observe(plot);
  }

  async function init() {
    const targets = document.querySelectorAll('[data-chart]');
    if (!targets.length) return;
    let data;
    try {
      const response = await fetch('static/data/charts.json', { cache: 'no-cache' });
      data = await response.json();
    } catch (error) {
      console.warn('charts: could not load data', error);
      return;
    }
    targets.forEach((container) => {
      const kind = container.dataset.chart;
      if (kind === 'online-steps') {
        const d = data.online_steps;
        lineChart(container, {
          title: 'Median ADD over calibration steps (25 placements, real robot)',
          xs: d.steps, xName: 'Step', xFormat: (v) => String(v), xLabel: 'Calibration step',
          yMin: 1.0, yMax: 3.0, yTicks: [1.0, 1.5, 2.0, 2.5, 3.0], yTickFormat: (v) => v.toFixed(1),
          yLabel: 'Median ADD (cm)', yFormat: (v) => v.toFixed(2), unit: ' cm', nullText: 'no estimate yet',
          shadeFirst: 'no estimate yet', series: d.series,
        });
      } else if (kind === 'ablation') {
        const d = data.ablation;
        barChart(container, {
          title: 'Each component, removed in turn',
          bars: d.variants, valueName: 'AUC@10 cm', unit: '%', format: (v) => v.toFixed(1),
          yMin: 0, yMax: 80, yTicks: [0, 20, 40, 60, 80], yTickFormat: (v) => v + '%', yLabel: 'AUC@10 cm (%)',
        });
      } else if (kind === 'scaling') {
        const d = data.scaling;
        lineChart(container, {
          title: 'Number of initial candidates',
          xs: d.candidates, log: true, xName: 'Candidates', xFormat: (v) => String(v), xLabel: 'Initial candidates (log scale)',
          yMin: 0, yMax: 80, yTicks: [0, 20, 40, 60, 80], yTickFormat: (v) => v + '%',
          yLabel: 'AUC@10 cm (%)', yFormat: (v) => v.toFixed(1), unit: '%', series: d.series,
        });
      }
    });
  }

  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init);
  else init();
}());
