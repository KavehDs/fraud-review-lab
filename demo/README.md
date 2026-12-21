# Interactive portfolio demo

[Open Fraud Review Lab](https://kavehds.github.io/fraud-review-lab/)

The public demo reads the published aggregate results for months 6, 7 and their pooled evaluation. It serves a static page without external scripts or analytics. No individual application, score, model weight or raw dataset is needed.

- Compare three challengers with the original LightGBM at a fixed monthly review capacity of 5%.
- Inspect replacements, paired uncertainty, group error rates and monthly consistency.
- Change hypothetical review criteria without changing model outcomes. These thresholds have no regulatory or deployment status.
- Export all four rankings for the selected period. CSV rates are fractions. Group counts use the same overall queue.

## Local build

Run from the repository root with Node.js. The first two commands use only the Python and Node standard libraries.

```sh
python scripts/verify.py
node demo/build.cjs
npm install --prefix demo-tools --no-save playwright
```

For browser checks, make Playwright available on the Node module path. For example, on a POSIX shell run the following.

```sh
demo-tools/node_modules/.bin/playwright install chromium
NODE_PATH="$PWD/demo-tools/node_modules" node demo/test.cjs
```

Open `dist/index.html` locally. The browser test checks 36 combinations, responsive layouts, CSV export and threshold controls. It also generates the overview screenshot and link preview. The GitHub Pages branch hosts the generated files separately from the source branch.

[Evidence and limitations](../MODEL_CARD.md) · [Data attribution](../DATA.md)
