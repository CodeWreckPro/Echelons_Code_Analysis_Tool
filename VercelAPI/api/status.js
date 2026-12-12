export default async function handler(req, res) {
  const origin = process.env.ALLOWED_ORIGIN || '*';
  res.setHeader('Access-Control-Allow-Origin', origin);
  res.setHeader('Access-Control-Allow-Methods', 'GET, OPTIONS');
  res.setHeader('Access-Control-Allow-Headers', 'Content-Type');

  if (req.method === 'OPTIONS') return res.status(204).end();
  if (req.method !== 'GET') return res.status(405).json({ error: 'Method not allowed' });

  const { owner, repo, dispatched_at } = req.query;
  if (!owner || !repo) {
    return res.status(400).json({ error: 'Missing owner or repo query parameters' });
  }

  const ghOwner = process.env.GITHUB_OWNER?.trim();
  const ghRepo = process.env.GITHUB_REPO?.trim();
  const pat = process.env.GITHUB_PAT?.trim();
  if (!pat || !ghOwner || !ghRepo) {
    return res.status(500).json({ error: 'Missing Vercel GitHub configuration environment variables' });
  }

  const ghHeaders = {
    Accept: 'application/vnd.github+json',
    Authorization: `Bearer ${pat}`,
    'User-Agent': 'echolens-status',
  };

  try {
    const runsResp = await fetch(
      `https://api.github.com/repos/${ghOwner}/${ghRepo}/actions/workflows/generate-insights.yml/runs?event=workflow_dispatch&per_page=10`,
      { headers: ghHeaders, cache: 'no-store' }
    );

    if (!runsResp.ok) {
      return res.status(200).json({ status: 'queued', step_label: 'Waiting for GitHub Actions...' });
    }

    const runsData = await runsResp.json();
    const runs = Array.isArray(runsData.workflow_runs) ? runsData.workflow_runs : [];
    const dispatchedMs = dispatched_at ? Date.parse(String(dispatched_at)) : NaN;
    const matchingRuns = Number.isFinite(dispatchedMs)
      ? runs.filter((r) => Date.parse(r.created_at) >= dispatchedMs - 30000)
      : runs;

    const latest = matchingRuns[0];
    if (!latest) {
      return res.status(200).json({ status: 'queued', step_label: 'Waiting for GitHub Actions run to start...' });
    }

    if (latest.status === 'completed') {
      if (latest.conclusion === 'success') {
        return res.status(200).json({ status: 'completed', step_label: 'Deploying insights to GitHub Pages...' });
      }
      return res.status(200).json({ status: 'error', error: `Workflow ended with ${latest.conclusion}` });
    }

    return res.status(200).json({
      status: latest.status === 'in_progress' ? 'analyzing' : 'queued',
      step_label:
        latest.status === 'in_progress'
          ? 'Analyzing repository & generating AI insights...'
          : 'Queued in GitHub Actions...',
    });
  } catch (err) {
    return res.status(500).json({ error: err instanceof Error ? err.message : String(err) });
  }
}
