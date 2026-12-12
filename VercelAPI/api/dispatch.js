export default async function handler(req, res) {
  const origin = process.env.ALLOWED_ORIGIN || '*';
  res.setHeader('Access-Control-Allow-Origin', origin);
  res.setHeader('Access-Control-Allow-Methods', 'POST, OPTIONS');
  res.setHeader('Access-Control-Allow-Headers', 'Content-Type');

  if (req.method === 'OPTIONS') return res.status(204).end();
  if (req.method !== 'POST') return res.status(405).json({ error: 'Method not allowed' });

  let body = req.body;
  if (typeof body === 'string') {
    try {
      body = JSON.parse(body);
    } catch {
      body = {};
    }
  }

  const rawUrl = String(body?.repo_url || '')
    .trim()
    .replace(/\/+$/, '')
    .replace(/\.git$/, '')
    .replace(/\/+$/, '');
  const match = rawUrl.match(/^https:\/\/github\.com\/([a-zA-Z0-9._-]+)\/([a-zA-Z0-9._-]+)$/i);
  if (!match) {
    return res.status(400).json({ error: 'Invalid GitHub repository URL. Expected https://github.com/owner/repo.git' });
  }

  const [, owner, repo] = match;
  const pat = process.env.GITHUB_PAT?.trim();
  const ghOwner = process.env.GITHUB_OWNER?.trim();
  const ghRepo = process.env.GITHUB_REPO?.trim();

  if (!pat || !ghOwner || !ghRepo) {
    return res.status(500).json({
      error: 'Vercel server is missing required environment variables (GITHUB_PAT, GITHUB_OWNER, or GITHUB_REPO).',
    });
  }

  const publicHeaders = {
    Accept: 'application/vnd.github+json',
    'User-Agent': 'echolens-dispatch',
  };
  const ghHeaders = {
    ...publicHeaders,
    Authorization: `Bearer ${pat}`,
  };

  try {
    // 1. Verify target repo exists and is public without repo-scoped PAT (fine-grained PATs 404 on other repos)
    let lookupHeaders = publicHeaders;
    let repoResp = await fetch(`https://api.github.com/repos/${owner}/${repo}`, { headers: lookupHeaders });
    if (repoResp.status === 403 || repoResp.status === 429) {
      lookupHeaders = ghHeaders;
      repoResp = await fetch(`https://api.github.com/repos/${owner}/${repo}`, { headers: lookupHeaders });
    }

    if (!repoResp.ok) {
      if (repoResp.status === 404) {
        return res.status(404).json({ error: 'Public GitHub repository not found' });
      }
      const upstream = await repoResp.json().catch(() => ({}));
      return res.status(repoResp.status).json({
        error: upstream.message || `GitHub API error (${repoResp.status}) while looking up ${owner}/${repo}`,
      });
    }

    const repoData = await repoResp.json();
    if (repoData.private) {
      return res.status(403).json({ error: 'Private repositories are not supported' });
    }

    const branchResp = await fetch(
      `https://api.github.com/repos/${owner}/${repo}/commits/${encodeURIComponent(repoData.default_branch)}`,
      { headers: lookupHeaders }
    );
    const headSha = branchResp.ok ? (await branchResp.json()).sha : '';

    // 2. Check gh-pages cache by comparing stored head_sha
    const metaUrl = `https://raw.githubusercontent.com/${ghOwner}/${ghRepo}/gh-pages/insights/${owner}/${repo}-meta.json?t=${Date.now()}`;
    const metaResp = await fetch(metaUrl, { cache: 'no-store' });
    if (metaResp.ok) {
      const meta = await metaResp.json().catch(() => null);
      if (meta && headSha && meta.head_sha === headSha) {
        return res.status(200).json({ status: 'cached', owner, repo, sha: headSha });
      }
    }

    // 3. Trigger GitHub Actions workflow_dispatch on the workflow repo's default branch (e.g., master or main)
    let workflowRef = process.env.GITHUB_REF?.trim();
    if (!workflowRef) {
      const wfRepoResp = await fetch(`https://api.github.com/repos/${ghOwner}/${ghRepo}`, { headers: ghHeaders });
      const wfRepoData = wfRepoResp.ok ? await wfRepoResp.json().catch(() => null) : null;
      workflowRef = wfRepoData?.default_branch || 'master';
    }

    const dispatchedAt = new Date().toISOString();
    const requestId = globalThis.crypto.randomUUID();
    const dispatchResp = await fetch(
      `https://api.github.com/repos/${ghOwner}/${ghRepo}/actions/workflows/generate-insights.yml/dispatches`,
      {
        method: 'POST',
        headers: { ...ghHeaders, 'Content-Type': 'application/json' },
        body: JSON.stringify({
          ref: workflowRef,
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
      dispatched_at: dispatchedAt,
    });
  } catch (err) {
    return res.status(500).json({ error: err instanceof Error ? err.message : String(err) });
  }
}
