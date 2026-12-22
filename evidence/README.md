# Evidence

`syn-eval` is 400 cases from 8 scenario families that were not used to design the method: `average`, `floors`, `loan_period`, `recipe_ratio`, `transfer_rooms`, `capacity_units`, `relative_date`, `queue`. A code-only generator wrote them; no language model was involved. An independent checker re-derives every label, and one bad row stops the build.

| Path | What |
|---|---|
| `inputs/syn_eval.csv`, `gold/syn_eval.gold.csv` | cases and labels |
| `predictions/syn_*.csv` | saved outputs of three runs |
| `syn_generator/` | the generator and its checker |
| `score.py` | scoring and paired comparison, standard library only |

```bash
python score.py --all                                            # from this folder
cd syn_generator && python -m scripts.build_syn_eval 40 80 eval  # rebuild the test set
```

The rebuilt `syn_eval.csv` should have sha256 `c93b97cf7cd2bceb6b4ad07ff345db10fbe2d3e0170a9693d69798bd2d919b2e`.
