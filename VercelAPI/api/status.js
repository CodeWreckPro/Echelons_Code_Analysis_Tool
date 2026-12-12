export default async function handler(req, res) {
  const origin = process.env.ALLOWED_ORIGIN || '*';
  res.setHeader('Access-Control-Allow-Origin', origin);
  res.setHeader('Access-Control-Allow-Methods', 'GET, OPTIONS');
  res.setHeader('Access-Control-Allow-Headers', 'Content-Type');

  if (req.method === 'OPTIONS') return res.status(204).end();
  if (req.method !== 'GET') return res.status(405).json({ error: 'Method not allowed' });

  const { owner, repo } = req.query;
  if (!owner || !repo) {
    return res.status(400).json({ error: 'Missing owner or repo query parameters' });
  }

  const ghHeaders = {
    Accept: 'application/vnd.github+json',
    Authorization: `Bearer ${process.env.GITHUB_PAT}`,
    'User-Agent': 'echolens-status',
  };

  try {
    const runsResp = await fetch(
      `https://api.github.com/repos/${process.env.GITHUB_OWNER}/${process.env.GITHUB_REPO}/actions/workflows/generate-insights.yml/runs?event=workflow_dispatch&per_page=5`,
      { headers: ghHeaders, cache: 'no-store' }
    );

    if (!runsResp.ok) {
      return res.status(200).json({ status: 'queued', step_label: 'Waiting for GitHub Actions...' });
    }

    const runsData = await runsResp.json();
    const latest = runsData.workflow_runs?.[0];
    if (!latest) {
      return res.status(200).json({ status: 'queued', step_label: 'Queued...' });
    }

    if (latest.status === 'completed') {
      if (latest.conclusion === 'success') {
        return res.status(200).json({ status: 'completed', step_label: 'Publishing results...' });
      }
      return res.status(200).json({ status: 'error', error: `Workflow ended with ${latest.conclusion}` });
    }

    return res.status(200).json({
      status: latest.status === 'in_progress' ? 'analyzing' : 'queued',
      step_label:
        latest.status === 'in_progress'
          ? 'Analyzing repository & generating AI insights...'
          : 'Queued...',
    });
  } catch (err) {
    return res.status(500).json({ error: err instanceof Error ? err.message : String(err) });
  }
}
