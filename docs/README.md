# Documentation

| Document | Contents |
|---|---|
| [plan.md](plan.md) | Goals, acceptance criteria and blind test design, written before the first score |
| [exam.md](exam.md) | The blind exam: entry, pass rule, procedure and result |
| [experiments.md](experiments.md) | Summary of the experiments behind the released model |

For scores and methods, see [bench/](../bench/README.md). For current limitations, see
[KNOWN_ISSUES.md](../KNOWN_ISSUES.md).

`plan.md` and `exam.md` are working records from November 2026, edited for release. Each one states what was changed. They were
written with Claude, an AI assistant, during development.

## Terms

| Term | Meaning |
|---|---|
| the 19 | The benchmark fires |
| the study | An earlier ELMFIRE study of the same fires, not included here |
| the study's 23 | The 19 plus Palisades, Eaton, Hurst and Kenneth |
| left out | Scored with parameters chosen without the fire's windstorm |
| bar, gate | Acceptance criterion, and the set of criteria a stage must meet |
| frozen | ELMFIRE's final configuration from the earlier study |
| `fit` to `fit6` | Successive fits. `fit5` is the released model |
| wind law | The fitted alternative to Rothermel's wind term |
| holding | The model's term for crews holding a stretch of the perimeter |
| sealed | Reserved for a blind test |

Some paths in `plan.md` and `exam.md`, such as `scripts/fire_engine/` and `data/fire-engine/`, refer to the original development
repository. The code is now in `src/flamelength/`, and the exam records are in [bench/exam/](../bench/exam/README.md).

## License

[CC BY 4.0](LICENSE.md)
