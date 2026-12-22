# The Liar's Chatroom

A 9B open model reads a chat log and a few facts, then answers a question that depends on who is telling the truth. It runs fully offline, on one or two consumer or Kaggle GPUs, inside a fixed time budget.

Entry for the Synergy '26 Kaggle competition (IIIT Bangalore, November 2026). Public leaderboard score: 0.99333.

## Accuracy is bought with tokens

Qwen3.5-9B (Q4_K_M, llama.cpp, greedy decoding), correct answers out of 400:

| Thinking cap | seen families | new families | tokens per case |
|---|---|---|---|
| 800 | 351 | 378 | about 800 |
| 1,200 | 378 | 392 | 1,200 |
| 1,600 | 391 | 398 | 1,550 |
| 2,000 | 392 | 397 | 1,840 |
| 3,000 | 398 | not run | 2,403 |
| **3,000 + early stop (final)** | **398** | **399** | **1,493** |

Tokens per case are measured on the seen families. Early stop ends the reasoning when the model starts to wrap up ("Conclusion", "Final Check"). It gives the same accuracy with 38% fewer tokens.

A 500-case rehearsal on Kaggle 2xT4 with the internet off scored 496.

## How it works

1. **Time notes.** Python works out the times and dates in the chat and adds them to the prompt, so the model does less arithmetic.
2. **One reasoning chain** at temperature 0, capped at 3,000 tokens. If it hits the cap, the kit forces a short answer.
3. **Early stop** on wrap-up headers.
4. **Time guard.** The kit measures tokens per second as it runs and lowers the cap if the budget is at risk. It always writes a complete CSV.

Changes to the method had to pass a paired test on at least 400 cases, with the rule written before the run: at least 4 more fixes than regressions, no loss on new families, and no family down by 2 or more.

## What didn't work

| Idea | Result |
|---|---|
| Qwen3-8B instead | 372 against 391 on seen families at 2,000 tokens |
| Richer time notes (durations, gaps, sorted timeline) | 377 against 377 seen, 386 against 391 new |
| LoRA on short reasoning traces | 559 against 552 of 568, 9% fewer tokens; below the bar set for it |

## Try it

```bash
cd evidence && python score.py --all     # rescore the saved new-family runs, no GPU
cd ../kit && bash setup.sh               # code checks, no GPU
```

To run the model, put the weights and a llama.cpp build in place as described in [kit/README.md](kit/README.md), then:

```bash
python predict.py --input cases.csv --output predictions.csv
```

## Limits

- The prompt was written after seeing the training families. The new-family test covers transfer, but its style is ours, not the organisers'.
- Some test inputs, never labels, were looked at early in the project. Nothing in the method is specific to them.
- Two identical runs at 8 slots agree on 96.75% to 97.5% of labels, because batching changes floating-point order. Totals move by about half a point.
- The seen-family and rehearsal sets are built from competition data, so they are not included here. Those rows of the table can't be rescored from this repo; the new-family rows at 1,200, 2,000 and 3,000 + early stop can.
