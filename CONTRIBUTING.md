# Contributing to FML

Contributions are welcome! Any code that fits within the broad scope of the library is welcome: building blocks for
parallel grids, particles and solvers, and anything in large-scale-structure cosmology built on them (see the
[README](README.md) for what the library covers). Bug reports, fixes, tests and documentation are just as welcome as
new features. If you are unsure whether something fits, open an [issue](https://github.com/HAWinther/FML/issues)
and ask.

Development happens in the `FMLDevelop` branch, so make pull requests against that branch.

## Fast, memory efficient and readable

FML is used for large simulations and analyses, so code should be fast and memory efficient. It should also be
readable: clear names and a clear structure, so that someone else can follow and maintain it.

Complicated code is fine when the performance or memory savings need it, as long as it is documented. Explain what the
code does and why it is written that way, for example the algorithm, the memory layout or the trick being used, and
give a reference where there is one.

## Do not duplicate what is already in the library

Before you add something, check whether the library already has it, and use that. For example:

- Splines: use `FML/Spline`, do not add your own spline
- ODEs: use `FML/ODESolver`
- Integration, root finding and other numerics: see `FML/Math`
- Grids and FFTs: use `FFTWGrid`; particles across MPI tasks: use `MPIParticles`
- Mass assignment and interpolation between particles and grids: see `FML/Interpolation`
- Reading parameters: use `LuaFileParser` / `ParameterMap`
- Cosmology, growth factors and power spectra: see `FML/Cosmology`

[CAPABILITIES.md](FML/CAPABILITIES.md) is an index of what is in the library, and the module READMEs describe each
module in more detail.

Write your own version only if you really need it, for example because the library version cannot do what you need
or is too slow for your use case, and justify it in the pull request. If the existing code is close to what you need,
consider extending it instead so that everyone benefits.

## Format the code

Format your code with the provided clang-format file, [FML/.clang-format](FML/.clang-format), before you submit:

```bash
clang-format -i path/to/YourFile.h path/to/YourFile.cpp
```

Most editors pick up the file automatically.

## Add tests

Add tests that demonstrate that your code works correctly. Where possible, compare against an analytic result, a
known limit or a reference code, not only against the code's own earlier output.

- Library tests live in `FML/tests` (run them with `make -C FML test`), and a module can have its own `tests` folder
  with a Makefile and a `run` target (as in e.g. `FML/LPT/tests`).
- Use the helpers in `FML/tests/TestHelpers.h` (`check`, `check_local`, `check_close`, ...) so that a failure gives
  a non-zero exit code and shows up in CI.
- If the code uses MPI, check that it gives the same results on 1, 2 and 4 MPI tasks.

Make sure the existing tests still pass before you submit. They run in CI on every push.
