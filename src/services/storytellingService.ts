import type { ChangeMetrics } from '../types.js';

export class StorytellingService {
  generateCommitStory(commitMessage: string, changes: ChangeMetrics[]) {
    const msgLower = commitMessage.toLowerCase();
    let commitType = 'other';
    if (/add|feature|implement/.test(msgLower)) commitType = 'feature';
    else if (/fix|bug|issue/.test(msgLower)) commitType = 'bugfix';
    else if (/refactor|clean|restructure/.test(msgLower)) commitType = 'refactor';
    else if (/optimize|performance|speed/.test(msgLower)) commitType = 'performance';
    else if (/security|vulnerability|secure/.test(msgLower)) commitType = 'security';

    const components = Array.from(
      new Set(
        changes.map((c) => {
          const parts = c.file_path.split('/');
          return parts.length > 1 ? parts[0] : 'core';
        })
      )
    );

    const totalLinesChanged = changes.reduce((sum, c) => sum + c.lines_added + c.lines_deleted, 0);
    const totalComplexityDelta = changes.reduce((sum, c) => sum + (c.complexity_after - c.complexity_before), 0);
    const impactLevel =
      totalLinesChanged > 500 || totalComplexityDelta > 20 || changes.length > 10
        ? 'high'
        : totalLinesChanged > 100 || totalComplexityDelta > 5 || changes.length > 3
          ? 'medium'
          : 'low';

    const impactMap: Record<string, string> = {
      high: 'This change has significant system-wide impact, affecting multiple components and requiring careful testing and deployment.',
      medium: 'This change has moderate impact on the system, affecting some key components with manageable risk.',
      low: 'This change has minimal system impact, affecting isolated components with low risk of side effects.',
    };

    const summary = commitMessage.slice(0, 100).trim() || 'Codebase update';
    const compStr = components.join(', ') || 'core';
    let purpose = summary;
    if (commitType === 'feature') purpose = `This change introduces ${summary} to ${compStr}, affecting the system's functionality.`;
    else if (commitType === 'bugfix') purpose = `This fixes ${summary} in ${compStr} by implementing necessary corrections.`;
    else if (commitType === 'refactor') purpose = `This refactors ${compStr} by ${summary}, improving code maintainability and readability.`;
    else if (commitType === 'performance') purpose = `This improves performance of ${compStr} by ${summary}, resulting in better system performance.`;
    else if (commitType === 'security') purpose = `This enhances security by ${summary} in ${compStr}, protecting against potential vulnerabilities.`;

    return {
      purpose,
      impact: impactMap[impactLevel],
      components,
    };
  }

  generatePrSummary(prUrl: string) {
    return {
      pr_url: prUrl,
      summary: {
        summary: `Pull request analysis prepared for ${prUrl}`,
        impact: 'Moderate',
        risk_level: 'Medium',
      },
    };
  }
}

export const storytellingService = new StorytellingService();
