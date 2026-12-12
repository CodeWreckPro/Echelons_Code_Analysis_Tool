export default async function handler(req, res) {
  const origin = process.env.ALLOWED_ORIGIN || '*';
  res.setHeader('Access-Control-Allow-Origin', origin);
  res.setHeader('Access-Control-Allow-Methods', 'POST, OPTIONS');
  res.setHeader('Access-Control-Allow-Headers', 'Content-Type');

  if (req.method === 'OPTIONS') return res.status(204).end();
  if (req.method !== 'POST') return res.status(405).json({ error: 'Method not allowed' });

  const rawUrl = String(req.body?.repo_url || '')
    .trim()
    .replace(/\.git$/, '')
    .replace(/\/$/, '');
  const match = rawUrl.match(/^https:\/\/github\.com\/([a-zA-Z0-9._-]+)\/([a-zA-Z0-9._-]+)$/i);
  if (!match) {
    return res.status(400).json({ error: 'Invalid GitHub repository URL. Expected https://github.com/owner/repo.git' });
  }

  const [, owner, repo] = match;
  const ghHeaders = {
    Accept: 'application/vnd.github+json',
    Authorization: `Bearer ${process.env.GITHUB_PAT}`,
    'User-Agent': 'echolens-dispatch',
  };

  try {
    // 1. Verify target repo exists and is public, and read default branch HEAD SHA
    const repoResp = await fetch(`https://api.github.com/repos/${owner}/${repo}`, { headers: ghHeaders });
    if (!repoResp.ok) {
      return res.status(404).json({ error: 'Public GitHub repository not found' });
    }
    const repoData = await repoResp.json();
    if (repoData.private) {
      return res.status(403).json({ error: 'Private repositories are not supported' });
    }

    const branchResp = await fetch(
      `https://api.github.com/repos/${owner}/${repo}/commits/${encodeURIComponent(repoData.default_branch)}`,
      { headers: ghHeaders }
    );
    const headSha = branchResp.ok ? (await branchResp.json()).sha : '';

    // 2. Check gh-pages cache by comparing stored head_sha
    const metaUrl = `https://raw.githubusercontent.com/${process.env.GITHUB_OWNER}/${process.env.GITHUB_REPO}/gh-pages/insights/${owner}/${repo}-meta.json?t=${Date.now()}`;
    const metaResp = await fetch(metaUrl, { cache: 'no-store' });
    if (metaResp.ok) {
      const meta = await metaResp.json().catch(() => null);
      if (meta && headSha && meta.head_sha === headSha) {
        return res.status(200).json({ status: 'cached', owner, repo, sha: headSha });
      }
    }

    // 3. Trigger GitHub Actions workflow_dispatch
    const requestId = globalThis.crypto.randomUUID();
    const dispatchResp = await fetch(
      `https://api.github.com/repos/${process.env.GITHUB_OWNER}/${process.env.GITHUB_REPO}/actions/workflows/generate-insights.yml/dispatches`,
      {
        method: 'POST',
        headers: { ...ghHeaders, 'Content-Type': 'application/json' },
        body: JSON.stringify({
          ref: 'main',
          inputs: {
            repo_url: `https://github.com/${owner}/${repo}.git`,
            request_id: requestId,
          },
        }),
      }
    );

    if (!dispatchResp.ok) {
      const errText = await dispatchResp.text();
      return res.status(dispatchResp.status).json({ error: errText });
    }

    return res.status(202).json({
      status: 'queued',
      owner,
      repo,
      sha: headSha,
      request_id: requestId,
    });
  } catch (err) {
    return res.status(500).json({ error: err instanceof Error ? err.message : String(err) });
  }
}
