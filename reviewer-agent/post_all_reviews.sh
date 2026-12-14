#!/bin/bash
# Post each finished whole-PR review (judge sonnet_pr, Kimi + lean-port ports) to its PR on the fork, gently:
# skip PRs that already carry a current review (a "Thanks for the PR" review), 3 minutes between PRs, 15 minutes
# after a GitHub refusal (secondary rate limit). post_review.py --replace clears the PR's older review comments first.
cd "$(dirname "$0")/.."
REPO=NathanHB/transformers
MAP="mimo_v2_flash:45144:2 axk1:46867:3 bailing_hybrid:49446:4 cwm:41199:5 deepseek_v2:36400:6 deepseek_v3:35926:7 deepseek_v32:41251:8 ernie4_5_moe:39228:9 glm:33823:10 hrm_text:46025:11 hunyuan_v1_moe:39606:12 hyperclovax:44956:13 kimi_linear:48250:14 lfm2:39340:15 lfm3:50322:16 longcat_flash:40730:17 minicpm3:41116:18 minimax:35831:19 nanochat:41634:20 nemotron_h:44390:21 olmo_1124:34551:22 phimoe:33363:23 solar_open:43244:24 youtu:43166:25"
current() { gh api "repos/$REPO/pulls/$1/reviews?per_page=100" -q '[.[] | select(.body|startswith("Thanks"))] | length' 2>/dev/null; }
for e in $MAP; do
  m=${e%%:*}; r=${e#*:}; up=${r%%:*}; pr=${r#*:}
  f=reviewer-agent/data/runs/sonnet_pr/$up/agent_kimi_lean4.json
  [ -f "$f" ] || { echo "$m: no review written"; continue; }
  c=$(current "$pr"); [ "${c:-0}" -gt 0 ] && continue
  for attempt in 1 2 3; do
    echo "$(date +%H:%M) $m -> PR $pr (attempt $attempt)"
    out=$(python3 reviewer-agent/post_review.py "$f" "reviewer-agent/data/runs/sonnet_pr/$up/agent_kimi_lean4.patch" "$REPO" "$pr" --replace 2>&1)
    echo "$out" | grep -E 'pullrequestreview|cleared' | tail -2
    if echo "$out" | grep -q 'pullrequestreview'; then sleep 180; break; fi
    c=$(current "$pr"); [ "${c:-0}" -gt 0 ] && { echo "  posted despite the error"; break; }
    echo "  GitHub refused; waiting 15 min"; sleep 900
  done
done
echo "done: $(for e in $MAP; do r=${e#*:}; c=$(current ${r#*:}); [ "${c:-0}" -gt 0 ] && echo x; done | wc -l) of 24 PRs carry a current review"
