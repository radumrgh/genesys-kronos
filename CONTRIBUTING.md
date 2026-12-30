# Contributing

Bug reports and pull requests are welcome.

## Reporting a bug

Open an issue with the command you ran, the seed and scenario, what you expected
and what happened. Runs are deterministic, so a seed and a tick number are
usually enough to reproduce a problem.

If you find a security problem, contact the maintainer privately instead of
opening a public issue.

## Setting up

Follow *Install* in the [README](README.md), then check that the tests pass:

```bash
python -m pytest tests -q -m "not slow"
```

The browser test is marked slow and is skipped unless node and Playwright are
installed (`npm install -g playwright && npx playwright install chromium`).

## Making a change

1. For anything larger than a fix, open an issue first.
2. Write a test that fails without your change. Test what a real engine run
   does, not only that a class exists or returns something.
3. Keep runs reproducible. Take random numbers from a named stream
   (`engine.streams.get("name")`), never from the global `random` module or from
   `hash()` of a string.
4. Do not commit databases, model checkpoints, logs or other output.
5. Open a pull request that says what changes for the user.

## Claims about behaviour

A module that runs is not a module that matters. A claim that something improves
or changes the villagers needs a comparison with the module switched off, on the
same seeds, with the numbers in the pull request.
