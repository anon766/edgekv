# GitHub setup

Run once, by dax (`daxdelvira`). Recorded here so the fork/submodule state is
explainable later.

## 0. Prerequisites

```bash
gh auth status        # must show 'repo' scope; ssh protocol is what we assume below
```

## 1. Create the repo — **private**

```bash
cd ~/daxwork/courses/cs6222/edgekv

gh repo create edgekv \
  --private \
  --source=. \
  --remote=origin \
  --description "Agent-aware KV-cache management for the edge-server autonomous-lab regime (CS6222)" \
  --push
```

**Why private to start** — three reasons, all reversible:

1. `docs/literature/` holds 9 published PDFs. The arXiv preprints are mostly fine to
   redistribute; the *Communications Chemistry* LIRA paper is open-access CC-BY, also
   fine. But "mostly fine" is not a license audit, and a private repo needs no audit.
2. `third_party/cachewise-coding-traces` has **no license** (see
   `docs/03-workloads.md`). Nothing of theirs is committed here, but pointing a public
   repo at unlicensed data invites confusion.
3. `docs/00-hypothesis.md` is preregistered. Freezing it privately, then opening the
   repo with the result, is a cleaner story than editing predictions in public.

Flip it whenever you like:

```bash
gh repo edit daxdelvira/edgekv --visibility public --accept-visibility-change-consequences
```

## 2. Add the three collaborators

Replace with their real GitHub usernames:

```bash
for u in TEAMMATE1 TEAMMATE2 TEAMMATE3; do
  gh api -X PUT "repos/daxdelvira/edgekv/collaborators/$u" -f permission=push
done

gh api "repos/daxdelvira/edgekv/collaborators" --jq '.[].login'   # verify
```

`push` = write access, which is what `CONTRIBUTING.md` assumes (branch + PR, no
direct pushes to `main`).

## 3. Protect `main`

**Attempted 2026-09-14 — 403:** *"Upgrade to GitHub Pro or make this repository
public to enable this feature."* Branch protection on a private repo needs Pro/Team.

Three ways out, in order of preference:

1. **GitHub Student Developer Pack** — a `@gatech.edu` address qualifies, and it
   includes Pro at no cost. Apply at <https://education.github.com/pack>, then re-run
   the call below. This is the only option that keeps the repo private *and* enforces
   the rule.
2. Go public later (`gh repo edit ... --visibility public`) — protection turns on free.
3. Until then the `CONTRIBUTING.md` rule is honour-system. It is the actual fallback
   we are running on; say so at the kickoff so nobody assumes the server is enforcing
   PRs.

Once Pro is active:

```bash
gh api -X PUT "repos/daxdelvira/edgekv/branches/main/protection" \
  --input - <<'JSON'
{
  "required_status_checks": null,
  "enforce_admins": false,
  "required_pull_request_reviews": {"required_approving_review_count": 1},
  "restrictions": null,
  "allow_force_pushes": false,
  "allow_deletions": false
}
JSON
```

## 4. Fork `agentic-kv-cache` and repoint the submodule

We fork this one because we extend its engine substantially — the "forked" kind in
`CONTRIBUTING.md`. The other four stay read-only upstream pins.

**Done 2026-09-14** — fork lives at <https://github.com/daxdelvira/agentic-kv-cache>,
submodule repointed, pin `73e7e46` verified reachable on the fork.

```bash
cd ~/daxwork/courses/cs6222/edgekv

# 4a. fork (no clone — we already have the submodule checkout)
gh repo fork gauravapiscean/agentic-kv-cache --clone=false --remote=false

# 4b. point the submodule at our fork
git submodule set-url third_party/agentic-kv-cache \
  git@github.com:daxdelvira/agentic-kv-cache.git
git submodule sync third_party/agentic-kv-cache

# 4c. inside the submodule: origin = our fork, upstream = theirs
cd third_party/agentic-kv-cache
git remote set-url origin git@github.com:daxdelvira/agentic-kv-cache.git
git remote add upstream https://github.com/gauravapiscean/agentic-kv-cache.git
git fetch origin
git remote -v
cd ../..

# 4d. commit the URL change (the pinned SHA does not move — a fork has every commit)
git add .gitmodules
git commit -m "Point agentic-kv-cache submodule at our fork"
git push
```

Verify the pin survived:

```bash
git submodule status third_party/agentic-kv-cache
# expect: 73e7e46807d007726e69c636deb2792439850757 ... (heads/main)
```

## 5. Confirm a teammate can actually clone it

This is the acceptance test for the whole scaffold. Have someone else run:

```bash
git clone --recurse-submodules git@github.com:daxdelvira/edgekv.git
cd edgekv
./scripts/bootstrap.sh
./scripts/check.sh
```

**If any step needed a manual fix, that's a bug in the scaffold — file it.**

`./scripts/fetch_traces.sh` pulls ~1.1 GB and is only needed to run E0 locally.

## Notes

- Push size is ~18 MB (the PDFs). Submodule *contents* are not stored in this repo —
  only the pinned SHAs — so the 968 MB of downloaded traces and the 177 MB Uni-Lab-OS
  checkout stay local.
- `gh` currently lacks the `workflow` scope. If we add GitHub Actions later:
  `gh auth refresh -h github.com -s workflow`.
