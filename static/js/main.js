// Assets that are not on the server yet are replaced by a labeled placeholder box.
// Every <img> or <video> with a data-asset attribute is checked; the attribute holds
// the description shown in the placeholder (see ASSETS.md).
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
      if (!response.ok) replaceWithPlaceholder(el, path);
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

// Teaser: play once at 1x when scrolled into view, then settle on the static figure.
function initTeaser() {
  const teaserVideo = document.getElementById('teaser-video');
  const teaserImage = document.getElementById('teaser-image');
  if (!teaserImage) return;
  const showStaticTeaser = () => {
    if (teaserVideo) teaserVideo.style.display = 'none';
    teaserImage.style.display = teaserImage.tagName === 'IMG' ? 'block' : 'flex';
  };
  if (!teaserVideo || teaserVideo.tagName !== 'VIDEO') {
    // Video missing: show its placeholder if there is one, else the image.
    if (!teaserVideo) showStaticTeaser();
    return;
  }
  if (!('IntersectionObserver' in window)) { showStaticTeaser(); return; }
  const teaserObserver = new IntersectionObserver((entries) => {
    entries.forEach((entry) => {
      if (entry.isIntersecting) {
        teaserVideo.playbackRate = 1;
        teaserVideo.play().catch(showStaticTeaser);
      } else if (!teaserVideo.paused) {
        teaserVideo.pause();
      }
    });
  }, { threshold: 0.3 });
  teaserObserver.observe(teaserVideo);
  teaserVideo.addEventListener('ended', () => {
    teaserObserver.unobserve(teaserVideo);
    showStaticTeaser();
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

// "Video" button: scroll to the summary video and play it with sound.
function initVideoLink() {
  const videoLink = document.getElementById('video-link');
  const videoHeader = document.getElementById('video');
  if (!videoLink || !videoHeader) return;
  videoLink.addEventListener('click', async (event) => {
    event.preventDefault();
    videoHeader.scrollIntoView({ behavior: 'smooth', block: 'start' });
    history.pushState(null, '', '#video');
    const summaryVideo = document.getElementById('summary-video');
    if (!summaryVideo || summaryVideo.tagName !== 'VIDEO') return;
    summaryVideo.muted = false;
    summaryVideo.volume = 1.0;
    summaryVideo.currentTime = 0;
    try {
      await summaryVideo.play();
    } catch (error) {
      console.warn('Video playback was blocked by the browser:', error);
    }
  });
}

document.addEventListener('DOMContentLoaded', async () => {
  initBibtexCopy();
  initVideoLink();
  await checkAssets();
  initGalleryVideos();
  initTeaser();
});
