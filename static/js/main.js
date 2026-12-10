// Assets that are not on the server yet are replaced by a labeled placeholder box.
// Every <img> or <video> with a data-asset attribute is checked; the attribute holds
// the description shown in the placeholder (see ASSETS.md). An element marked
// data-optional is removed instead.
function assetPath(el) {
  if (el.tagName === 'VIDEO') {
    const source = el.querySelector('source');
    return source ? source.getAttribute('src') : el.getAttribute('src');
  }
  return el.getAttribute('src');
}

function replaceWithPlaceholder(el, path) {
  const box = document.createElement('div');
  box.className = 'asset-placeholder';
  if (el.id) box.id = el.id;
  if (el.style.cssText) box.style.cssText = el.style.cssText;
  box.style.background = '';
  box.style.objectFit = '';
  box.style.aspectRatio = el.dataset.aspect || '16 / 9';
  box.style.height = 'auto';
  box.innerHTML = '<div class="ph-tag">ASSET PLACEHOLDER</div><div class="ph-path"></div><div class="ph-desc"></div>';
  box.querySelector('.ph-path').textContent = path;
  box.querySelector('.ph-desc').textContent = el.dataset.asset;
  el.replaceWith(box);
}

async function checkAssets() {
  const elements = Array.from(document.querySelectorAll('[data-asset]'));
  await Promise.all(elements.map(async (el) => {
    const path = assetPath(el);
    try {
      const response = await fetch(path, { method: 'HEAD' });
      if (response.ok) return;
      if (el.hasAttribute('data-optional')) el.remove();
      else replaceWithPlaceholder(el, path);
    } catch (error) {
      // Opened from file:// or offline: leave the element alone.
    }
  }));
}

function initGalleryVideos() {
  if (!('IntersectionObserver' in window)) return;
  const videoObserver = new IntersectionObserver((entries) => {
    entries.forEach((entry) => {
      const video = entry.target;
      if (entry.isIntersecting) {
        if (video.paused) video.play().catch(() => {});
      } else if (!video.paused) {
        video.pause();
      }
    });
  }, { threshold: 0.2 });
  document.querySelectorAll('video.gallery-video').forEach((video) => {
    video.removeAttribute('autoplay');
    videoObserver.observe(video);
  });
}

// Animated figures (teaser, Fig. 2): the video plays once at 1x when scrolled into view, then the
// figure settles on its static image. Without the video (optional asset) the image shows directly.
function initPlayOnceFigure(figure) {
  const video = figure.querySelector('video.play-once-video');
  const image = figure.querySelector('.play-once-image');
  if (!image) return;
  const showStatic = () => {
    if (video) video.style.display = 'none';
    image.style.display = image.tagName === 'IMG' ? 'block' : 'flex';
  };
  if (!video || !('IntersectionObserver' in window)) { showStatic(); return; }
  const observer = new IntersectionObserver((entries) => {
    entries.forEach((entry) => {
      if (entry.isIntersecting) {
        video.playbackRate = 1;
        video.play().catch(showStatic);
      } else if (!video.paused) {
        video.pause();
      }
    });
  }, { threshold: 0.3 });
  observer.observe(video);
  video.addEventListener('ended', () => {
    observer.unobserve(video);
    showStatic();
  });
}

function initBibtexCopy() {
  const copyBtn = document.getElementById('copy-bibtex');
  if (!copyBtn) return;
  copyBtn.addEventListener('click', function () {
    const text = document.getElementById('bibtex-text').textContent;
    navigator.clipboard.writeText(text).then(() => {
      this.textContent = 'Copied!';
      setTimeout(() => { this.textContent = 'Copy'; }, 2000);
    });
  });
}

// Random DROID episodes: one draggable slider per manifest entry, stock calibration (left) vs.
// HECK (right). Built before the asset check so missing files become placeholders.
function makeCompareMedia(src, side, label, aspect) {
  const isVideo = /\.(mp4|webm)$/i.test(src);
  const el = document.createElement(isVideo ? 'video' : 'img');
  if (isVideo) {
    el.muted = true; el.loop = true; el.playsInline = true; el.preload = 'metadata';
    el.className = 'gallery-video cs-media cs-' + side;
    const source = document.createElement('source');
    source.src = src; source.type = 'video/mp4';
    el.appendChild(source);
  } else {
    el.src = src; el.alt = label; el.className = 'cs-media cs-' + side; el.loading = 'lazy';
  }
  el.dataset.asset = label;
  el.dataset.aspect = aspect;
  return el;
}

function initCompareSlider(slider) {
  const setPos = (clientX) => {
    const rect = slider.getBoundingClientRect();
    const pct = Math.min(100, Math.max(0, ((clientX - rect.left) / rect.width) * 100));
    slider.style.setProperty('--pos', pct + '%');
  };
  let dragging = false;
  slider.addEventListener('pointerdown', (e) => { dragging = true; slider.setPointerCapture(e.pointerId); setPos(e.clientX); });
  slider.addEventListener('pointermove', (e) => { if (dragging) setPos(e.clientX); });
  const stop = () => { dragging = false; };
  slider.addEventListener('pointerup', stop);
  slider.addEventListener('pointercancel', stop);
  slider.addEventListener('keydown', (e) => {
    const cur = parseFloat(slider.style.getPropertyValue('--pos')) || 50;
    if (e.key === 'ArrowLeft' || e.key === 'ArrowRight') {
      e.preventDefault();
      const next = Math.min(100, Math.max(0, cur + (e.key === 'ArrowLeft' ? -5 : 5)));
      slider.style.setProperty('--pos', next + '%');
    }
  });
  // Keep a video pair in step.
  const videos = slider.querySelectorAll('video');
  if (videos.length === 2) {
    const [a, b] = videos;
    a.addEventListener('play', () => { b.currentTime = a.currentTime; b.play().catch(() => {}); });
    a.addEventListener('pause', () => b.pause());
    a.addEventListener('timeupdate', () => { if (Math.abs(a.currentTime - b.currentTime) > 0.1) b.currentTime = a.currentTime; });
    b.classList.remove('gallery-video');
  }
}

async function buildDroidCompare() {
  const grid = document.getElementById('droid-compare');
  if (!grid) return;
  let manifest;
  try {
    const response = await fetch(grid.dataset.manifest, { cache: 'no-cache' });
    if (!response.ok) throw new Error(response.status);
    manifest = await response.json();
  } catch (error) {
    grid.remove();
    return;
  }
  const aspect = manifest.aspect || '16 / 9';
  (manifest.episodes || []).forEach((ep) => {
    const item = document.createElement('div');
    item.className = 'video-item';
    const label = document.createElement('p');
    label.className = 'item-label';
    label.textContent = ep.id;
    const slider = document.createElement('div');
    slider.className = 'compare-slider';
    slider.style.aspectRatio = aspect;
    slider.tabIndex = 0;
    slider.setAttribute('role', 'slider');
    slider.setAttribute('aria-label', 'Stock DROID calibration versus HECK for ' + ep.id);
    slider.appendChild(makeCompareMedia(ep.stock, 'left',
      ep.id + ': robot mask from DROID\'s shipped extrinsics (orange), every frame.', aspect));
    slider.appendChild(makeCompareMedia(ep.heck, 'right',
      ep.id + ': robot mask from the HECK estimate (purple), same frames.', aspect));
    slider.insertAdjacentHTML('beforeend',
      '<div class="cs-handle"></div><span class="cs-tag cs-tag-left">Stock DROID</span><span class="cs-tag cs-tag-right">HECK</span>');
    item.appendChild(label);
    item.appendChild(slider);
    grid.appendChild(item);
  });
}

document.addEventListener('DOMContentLoaded', async () => {
  initBibtexCopy();
  await buildDroidCompare();
  await checkAssets();
  document.querySelectorAll('.compare-slider').forEach((slider) => {
    // A pair with a missing file becomes one placeholder naming both files.
    if (slider.querySelector('.asset-placeholder')) {
      const paths = Array.from(slider.querySelectorAll('.cs-media, .asset-placeholder'))
        .map((el) => el.classList.contains('asset-placeholder') ? el.querySelector('.ph-path').textContent : assetPath(el));
      const fake = document.createElement('div');
      fake.dataset.asset = 'Same frames twice, from a randomly drawn DROID episode: the robot mask from DROID\'s shipped extrinsics (orange #e8bc95) and from the HECK estimate (purple #995bc6). Listed in static/data/droid_compare.json.';
      fake.dataset.aspect = slider.querySelector('[data-aspect]')?.dataset.aspect || '16 / 9';
      slider.replaceWith(fake);
      replaceWithPlaceholder(fake, paths.join('  +  '));
      return;
    }
    initCompareSlider(slider);
  });
  initGalleryVideos();
  document.querySelectorAll('figure.play-once-figure').forEach(initPlayOnceFigure);
});
