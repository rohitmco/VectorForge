# Working on the project

This is a learning project, so try to keep changes understandable.

- Keep the core search code in C++20.
- Do not add a ready-made vector search or ANN library.
- Add a small test when changing an algorithm or storage behaviour.
- Use comments to explain why a step is needed, not to repeat every line.
- Run the build and tests before considering a change complete:

```bash
cmake --build build -j
ctest --test-dir build --output-on-failure
```

If benchmark settings or algorithm behaviour change, update `README.md` and `DESIGN.md` too.
