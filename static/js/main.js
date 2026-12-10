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

document.addEventListener('DOMContentLoaded', async () => {
  initBibtexCopy();
  await checkAssets();
  initGalleryVideos();
  document.querySelectorAll('figure.play-once-figure').forEach(initPlayOnceFigure);
});
