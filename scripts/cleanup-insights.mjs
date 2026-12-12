import fs from 'node:fs';
import path from 'node:path';
import { execFileSync } from 'node:child_process';

function parseArgs(argv) {
  let dir = 'insights';
  let days = 7;
  for (let i = 0; i < argv.length; i++) {
    if (argv[i] === '--dir' && argv[i + 1]) dir = argv[++i];
    if (argv[i] === '--days' && argv[i + 1]) days = Number.parseInt(argv[++i], 10) || 7;
  }
  return { dir, days };
}

function getFileAgeDays(filePath) {
  // 1. Check embedded timestamp in JSON if available
  if (filePath.endsWith('.json')) {
    try {
      const content = JSON.parse(fs.readFileSync(filePath, 'utf-8'));
      const ts = content.generated_at || content.repo?.analyzed_at || content.dashboard?.generated_at;
      if (ts) {
        const ms = Date.parse(ts);
        if (!Number.isNaN(ms)) {
          return (Date.now() - ms) / (1000 * 60 * 60 * 24);
        }
      }
    } catch {
      // fall through to git commit timestamp
    }
  }

  // 2. Fallback to last git commit timestamp for the file
  try {
    const out = execFileSync('git', ['log', '-1', '--format=%ct', '--', filePath], {
      encoding: 'utf-8',
    }).trim();
    const sec = Number.parseInt(out, 10);
    if (!Number.isNaN(sec) && sec > 0) {
      return (Date.now() - sec * 1000) / (1000 * 60 * 60 * 24);
    }
  } catch {
    // ignore
  }

  return 0;
}

function walkAndClean(dirPath, maxDays) {
  if (!fs.existsSync(dirPath)) {
    console.log(`[cleanup] Directory ${dirPath} does not exist. Nothing to clean.`);
    return 0;
  }

  let deletedCount = 0;
  const entries = fs.readdirSync(dirPath, { withFileTypes: true });
  for (const entry of entries) {
    const full = path.join(dirPath, entry.name);
    if (entry.isDirectory()) {
      deletedCount += walkAndClean(full, maxDays);
      if (fs.readdirSync(full).length === 0) {
        fs.rmdirSync(full);
      }
    } else if (entry.isFile()) {
      const age = getFileAgeDays(full);
      if (age > maxDays) {
        fs.unlinkSync(full);
        deletedCount++;
        console.log(`[cleanup] Removed stale file (${age.toFixed(1)}d old): ${full}`);
      }
    }
  }
  return deletedCount;
}

const { dir, days } = parseArgs(process.argv.slice(2));
const removed = walkAndClean(path.resolve(dir), days);
console.log(`[cleanup] Done. Removed ${removed} file(s) older than ${days} day(s).`);
