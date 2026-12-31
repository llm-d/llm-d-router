const LIMIT = 8;

function eligible(pr) {
  if (pr.state === 'closed' || pr.draft === true) return false;
  if (pr.state !== 'open' || pr.draft !== false || !pr.user?.type) {
    throw new Error('Incomplete pull request state');
  }
  if (pr.user.type !== 'User') return false;
  const id = pr.user.id;
  if (!Number.isSafeInteger(id) && !(typeof id === 'string' && id.length)) {
    throw new Error('Missing or unsafe author ID');
  }
  return true;
}

module.exports = async ({ github, context, core, dryRun = true }) => {
  const { action, pull_request: event } = context.payload;
  if (!['opened', 'reopened', 'ready_for_review'].includes(action)) return 'ignored';
  const number = event?.number;
  if (!Number.isSafeInteger(number) || number < 1 ||
      (context.payload.number != null && context.payload.number !== number)) {
    throw new Error('Invalid trigger PR number');
  }

  const repo = context.repo;
  const getTrigger = async () => {
    const { data } = await github.rest.pulls.get({ ...repo, pull_number: number });
    if (data.number !== number || !data.node_id ||
        (event.node_id && event.node_id !== data.node_id)) {
      throw new Error('Trigger PR identity mismatch');
    }
    return data;
  };
  const trigger = await getTrigger();
  if (!eligible(trigger)) return 'ignored';
  const author = trigger.user.id;

  async function overLimit() {
    const pulls = await github.paginate(github.rest.pulls.list, {
      ...repo, state: 'open', sort: 'created', direction: 'asc', per_page: 100,
    });
    const seen = new Set();
    let others = 0;
    for (const pr of pulls) {
      if (!Number.isSafeInteger(pr.number) || pr.number < 1 || seen.has(pr.number)) {
        throw new Error('Invalid or duplicate PR in paginated results');
      }
      seen.add(pr.number);
      const active = eligible(pr);
      if (pr.number === number) {
        if (!active || pr.node_id !== trigger.node_id || pr.user.id !== author) {
          throw new Error('Trigger changed during pagination');
        }
        continue;
      }
      if (!active || pr.user.id !== author) continue;
      // Concurrent openings take slots in PR number order. Reopening or marking
      // ready must compete with all incumbents, even those with newer numbers.
      // REST has no admission order for concurrent reopen/ready transitions.
      if (action !== 'opened' || pr.number < number) others++;
    }
    if (!seen.has(number)) throw new Error('Trigger missing from open PRs');
    return others >= LIMIT;
  }

  if (!await overLimit()) return 'allowed';
  if (dryRun !== false) {
    core.info(`Dry run: would convert #${number} to draft (limit ${LIMIT}).`);
    return 'would-draft';
  }

  // Neither pagination nor the mutation is atomic with the final read.
  if (!await overLimit()) return 'allowed';
  const live = await getTrigger();
  if (!eligible(live)) return 'ignored';
  if (live.node_id !== trigger.node_id || live.user.id !== author) {
    throw new Error('Trigger PR changed identity');
  }
  const result = await github.graphql(`
    mutation($id: ID!) {
      convertPullRequestToDraft(input: {pullRequestId: $id}) {
        pullRequest { id isDraft }
      }
    }`, { id: live.node_id });
  const converted = result.convertPullRequestToDraft?.pullRequest;
  if (converted?.id !== live.node_id || converted.isDraft !== true) {
    throw new Error('Draft conversion was not confirmed');
  }
  return 'drafted';
};
