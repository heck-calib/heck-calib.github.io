// Keep three.js, the scene and the stream off the critical path.
(() => {
  const section = document.querySelector('#calibration[data-stream]');
  if (!section) return;
  const module = new URL('./viewer.js', document.currentScript.src);
  module.search = new URL(document.currentScript.src).search; // carry the ?v= cache version
  async function start() {
    try {
      await (await import(module)).mountCalibration(section);
    } catch (error) {
      section.querySelector('[data-cal="loading"]').textContent =
        'Interactive scene unavailable. Try reloading the page or use a browser with WebGL 2.';
      console.error('HECK calibration scene:', error);
    }
  }
  if ('IntersectionObserver' in window) {
    const observer = new IntersectionObserver(([entry]) => {
      if (entry.isIntersecting) {
        observer.disconnect();
        start();
      }
    }, { rootMargin: '180px' });
    observer.observe(section);
  } else {
    start();
  }
})();
