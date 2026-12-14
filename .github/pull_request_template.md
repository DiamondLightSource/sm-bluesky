<!-- Use "Fixes #<id>" only if this PR completes all acceptance criteria; otherwise "Part of #<id>, refs #<id>". -->
Fixes #ISSUE

### Summary
<!-- What changed and why (keep concise). -->
- 

### Breaking / Behaviour Changes
<!-- Remove if none. -->
- None

### Instructions to reviewer on how to test
1. Run `pytest <path> --cov=<module> --cov-report=term-missing`
2. <!-- Any manual / beamline / dummy-session steps -->

### Author checklist
- [ ] Atomic, parameterised tests added/updated; coverage maintained at 100%
- [ ] Documentation updated for user-facing changes
- [ ] Issue link matches scope (`Fixes` vs `Part of` / `refs`) and base branch is set correctly

### Checks for reviewer
- [ ] Would the PR title make sense to a user on a set of release notes?
- [ ] Do the changes match the linked issue's acceptance criteria?
