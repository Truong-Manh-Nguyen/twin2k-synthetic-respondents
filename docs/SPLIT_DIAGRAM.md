# Split diagram (pid-level, all waves)

```
Twin-2K-500 participants (2058 pid, same set in W1-3 and W4)            [EXTERNAL count]
│  role = hash(salt="twin2k500-scr-v1", pid)  — row-order independent, deterministic
├── DEV  ─┬─ dev_frame  15%  ─► real samples S (n=3..50) for prompt/λ/k development, pilot
│         └─ dev_truth  20%  ─► dev "truth" θ̂_j (dev products only)
└── TEST ─┬─ test_frame 25%  ─► real samples S for the final run      ┐ LOCKED (OutcomeGuard)
          └─ test_truth 40%  ─► final truth θ̂_j (test products only)   ┘ until the author unlock

40 purchase items (QID9_1..40, W4 target)
│  eligibility: ≥50 non-missing answers in every role (counts only, no Yes/No)
├── 10 dev products   (pilot uses the first 2)
├── 10 test products  (never touched before unlock; outcomes blocked even for dev pids)
└── reserve

Features: W1-3 demographics QID11–QID24 only.  Excluded everywhere: all QID9_* (W3 repeat + W4 target),
*_Q295, *_choice, randDollars*, price fields, full_persona/summary.
```
