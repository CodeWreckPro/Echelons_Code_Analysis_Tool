// EchoLens Frontend Environment Configuration
// Update VERCEL_API_BASE to your deployed Vercel project URL before pushing to GitHub Pages.
window.ECHOLENS_CONFIG = (() => {
  const host = window.location.hostname;
  const isGitHubPages = host.endsWith('github.io');
  const VERCEL_API_BASE = 'https://echelons-code-analysis-vercelapi.vercel.app';
  const PAGES_BASE =
    window.location.origin +
    window.location.pathname.replace(/\/index\.html$/, '').replace(/\/$/, '');

  return {
    isGitHubPages,
    dispatchUrl: isGitHubPages ? `${VERCEL_API_BASE}/api/dispatch` : '/api/dispatch',
    statusUrl: isGitHubPages ? `${VERCEL_API_BASE}/api/status` : '/api/status',
    pagesBase: PAGES_BASE,
    pollIntervalMs: isGitHubPages ? 3000 : 1000,
    maxPollTries: isGitHubPages ? 120 : 90,
  };
})();
