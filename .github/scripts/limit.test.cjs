const test = require('node:test');
const assert = require('node:assert/strict');
const limit = require('./limit.cjs');

const repo = { owner: 'llm-d', repo: 'llm-d-router' };
const author = { type: 'User', id: 123, login: 'alice' };
const pr = (number, fields = {}) => ({
  number, node_id: `PR_${number}`, state: 'open', draft: false, user: author, ...fields,
});
const first = n => Array.from({ length: n }, (_, i) => pr(i + 1));

function fixture(pulls = first(9), number = 9, action = 'opened') {
  const trigger = pr(number);
  const calls = [];
  const writes = [];
  const logs = [];
  const list = async params => {
    const { page, ...options } = params;
    assert.deepEqual(options, {
      ...repo, state: 'open', per_page: 100, sort: 'created', direction: 'asc',
    });
    calls.push(`list ${page}`);
    return { data: pulls.slice((page - 1) * 100, page * 100) };
  };
  const github = {
    rest: { pulls: {
      list,
      async get(params) {
        assert.deepEqual(params, { ...repo, pull_number: number });
        calls.push('get');
        return { data: structuredClone(trigger) };
      },
    } },
    async paginate(method, options) {
      assert.equal(method, list);
      const rows = [];
      for (let page = 1; ; page++) {
        const { data } = await method({ ...options, page });
        rows.push(...data);
        if (data.length < options.per_page) return rows;
      }
    },
    async graphql(query, variables) {
      calls.push('graphql');
      writes.push(variables);
      assert.match(query, /convertPullRequestToDraft\(input: \{pullRequestId: \$id\}\)/);
      assert.deepEqual(variables, { id: trigger.node_id });
      return { convertPullRequestToDraft: { pullRequest: { id: variables.id, isDraft: true } } };
    },
  };
  const context = { repo, payload: { action, number, pull_request: pr(number) } };
  const core = { info: message => logs.push(message) };
  const run = dryRun => limit({ github, context, core, dryRun });
  return { github, context, trigger, calls, logs, writes, run };
}

test('allows eight across forks and bases, ignoring drafts, bots and different IDs', async () => {
  const f = fixture([
    ...first(8), ...first(150).map(p => pr(p.number + 10, { draft: true })),
    pr(161, { user: { ...author, type: 'Bot' } }),
    pr(162, { user: { ...author, id: 456 } }),
  ], 8, 'ready_for_review');
  assert.equal(await f.run(false), 'allowed');
  assert.deepEqual(f.calls, ['get', 'list 1', 'list 2']);
});

test('counts the same ID after a rename across pages and drafts only the trigger', async () => {
  const f = fixture([
    ...first(100).map(p => ({ ...p, draft: true })),
    ...first(8).map(p => pr(p.number + 100, {
      user: { ...author, login: 'old-login' },
      base: { ref: p.number % 2 ? 'main' : 'release' }, head: { repo: { fork: true } },
    })), pr(109),
  ], 109);
  assert.equal(await f.run(false), 'drafted');
  assert.deepEqual(f.calls, ['get', 'list 1', 'list 2', 'list 1', 'list 2', 'get', 'graphql']);
  assert.deepEqual(f.writes, [{ id: 'PR_109' }]);
});

test('only a literal false enables writes', async () => {
  for (const value of [undefined, true, 'false', null, 0]) {
    const f = fixture();
    assert.equal(await f.run(value), 'would-draft');
    assert.match(f.logs[0], /#9/);
    assert.deepEqual(f.writes, []);
  }
});

test('ignores unrelated actions and checks live eligibility before listing', async () => {
  const other = fixture([], 9, 'synchronize');
  assert.equal(await other.run(false), 'ignored');
  assert.deepEqual(other.calls, []);
  for (const fields of [{ state: 'closed' }, { draft: true }, { user: { type: 'Bot' } }]) {
    const f = fixture();
    Object.assign(f.trigger, fields);
    assert.equal(await f.run(false), 'ignored');
    assert.deepEqual(f.calls, ['get']);
  }
});

test('two openings sharing the last slot keep the lower number regardless of list order', async () => {
  const a = fixture(first(9).reverse(), 8);
  const b = fixture(first(9), 9);
  assert.deepEqual(await Promise.all([a.run(false), b.run(false)]), ['allowed', 'drafted']);
  assert.deepEqual([...a.writes, ...b.writes], [{ id: 'PR_9' }]);
});

test('an old PR cannot bypass the limit by reopening or becoming ready', async () => {
  for (const action of ['reopened', 'ready_for_review']) {
    const f = fixture(first(9), 1, action);
    assert.equal(await f.run(false), 'drafted');
    assert.deepEqual(f.writes, [{ id: 'PR_1' }]);
  }
});

test('a freed slot or ineligible trigger cancels conversion', async () => {
  const pulls = first(9);
  const f = fixture(pulls);
  const paginate = f.github.paginate;
  f.github.paginate = async (...args) => {
    const rows = await paginate(...args);
    pulls.shift();
    return rows;
  };
  assert.equal(await f.run(false), 'allowed');
  assert.deepEqual(f.writes, []);
  for (const change of [{ state: 'closed' }, { draft: true }, { user: { type: 'Bot' } }]) {
    const g = fixture();
    const get = g.github.rest.pulls.get;
    g.github.rest.pulls.get = async params => {
      const result = await get(params);
      Object.assign(g.trigger, change);
      return result;
    };
    assert.equal(await g.run(false), 'ignored');
    assert.deepEqual(g.writes, []);
  }
});

test('ambiguous reads and failed rechecks never write', async () => {
  for (const pulls of [first(8), [...first(9), pr(1)], [...first(9), pr(10, { draft: null })],
    [...first(9), pr(10, { user: { type: 'User' } })]]) {
    const f = fixture(pulls);
    await assert.rejects(f.run(false), /missing|duplicate|Incomplete|unsafe/);
    assert.deepEqual(f.writes, []);
  }
  const f = fixture();
  const paginate = f.github.paginate;
  f.github.paginate = async (...args) => {
    f.github.paginate = async () => { throw new Error('rate limited'); };
    return paginate(...args);
  };
  await assert.rejects(f.run(false), /rate limited/);
  assert.deepEqual(f.writes, []);
  const g = fixture();
  g.context.payload.pull_request.node_id = 'PR_10';
  await assert.rejects(g.run(false), /identity mismatch/);
  assert.deepEqual(g.writes, []);
});
