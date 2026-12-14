# Sample runs

Generate both required runs with your own keys:

```bash
python run_samples.py
```

This creates two folders here, each with `brief.json`, `brief.md` and `questions.md`:

1. `sample1_clear_data_analyst_bangalore/`: a clear request that goes straight through (no pause)
2. `sample2_ambiguous_engineer_texas/`: "Engineer, Texas" triggers the clarifying pause. The answer was typed by a human when running `python main.py "Engineer" "Texas"`.

Commit the generated folders to your repo.
