#!/usr/bin/env bash
# Re-runs the CI and Nightly runs that failed only because GitHub had no runner for a job (macOS, since 2026-12):
# such a job is cancelled without a step, with the annotation "The job was not acquired by Runner". Run hourly by
# .github/workflows/rerun-no-runner.yml; docs/ci.md has the rules.
#
#   tools/rerun-no-runner.sh [RUN_ID...]    without ids: the newest run of each workflow, event and branch, last 24 h
#
# Needs gh with GH_REPO or GITHUB_REPOSITORY; DRY_RUN=1 only says what it would do. A run is left alone when anything else
# in it failed or was cancelled (a real failure stays red), and after MAX_ATTEMPTS attempts.
set -euo pipefail
repo=${GH_REPO:-${GITHUB_REPOSITORY:?set GH_REPO to owner/name}}
max=${MAX_ATTEMPTS:-5}
aggregates='(^| / )(golden|cross-os \([^)]*\))$' # fail with a shard of theirs, which is judged by itself

# The newest run only: an older one of the same branch shares its concurrency group, so re-running it would cancel the
# newest. A pull request's run counts while the pull request is open and still at that commit (a fork's is never listed).
candidates() {
  local since workflow
  since=$(date -u -d '24 hours ago' +%Y-%m-%dT%H:%M:%SZ)
  for workflow in ci.yml nightly.yml; do
    gh api -X GET "repos/$repo/actions/workflows/$workflow/runs" -f created=">=$since" -F per_page=100 --jq '
      .workflow_runs | group_by([.event, .head_branch])[] | max_by(.run_number)
      | select(.status == "completed" and .conclusion == "failure")
      | select(.event != "pull_request" or (.head_sha as $sha | any(.pull_requests[]; .head.sha == $sha)))
      | .id'
  done
}

judge() {
  local run=$1 attempt status conclusion id name result runner lost='' other=''
  read -r attempt status conclusion < <(gh api "repos/$repo/actions/runs/$run" --jq '"\(.run_attempt) \(.status) \(.conclusion)"')
  if [ "$status $conclusion" != 'completed failure' ]; then echo "$run: $status $conclusion, nothing to do"; return; fi
  while IFS=$'\t' read -r id result runner name; do
    if [ "$result" = cancelled ] && [ "$runner" = 0 ] \
      && gh api "repos/$repo/check-runs/$id/annotations" --jq '.[].message' | grep 'not acquired by Runner' > /dev/null; then
      lost+="${lost:+, }$name"
    elif ! { [ "$result" = failure ] && [[ $name =~ $aggregates ]]; }; then
      other+="${other:+, }$name ($result)"
    fi
  done < <(gh api --paginate "repos/$repo/actions/runs/$run/jobs?per_page=100" --jq '
    .jobs[] | select(.conclusion != "success" and .conclusion != "skipped") | [.id, .conclusion, .runner_id // 0, .name] | @tsv')
  if [ -z "$lost" ]; then echo "$run: every job got a runner, left alone: $other"
  elif [ -n "$other" ]; then echo "$run: no runner for $lost, but left alone for $other"
  elif [ "$attempt" -ge "$max" ]; then echo "$run: no runner for $lost after $attempt attempts, giving up"
  elif [ -n "${DRY_RUN:-}" ]; then echo "$run: would re-run (attempt $attempt): no runner for $lost"
  else
    gh api -X POST "repos/$repo/actions/runs/$run/rerun-failed-jobs" > /dev/null
    echo "$run: re-running (attempt $attempt): no runner for $lost"
  fi
}

runs=("$@")
if [ $# = 0 ]; then
  list=$(candidates)
  mapfile -t runs < <(printf '%s' "$list" | grep . || true)
fi
if [ ${#runs[@]} = 0 ]; then echo 'No failed run to look at.'; fi
for run in "${runs[@]}"; do judge "$run"; done
