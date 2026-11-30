# 0006: Deterministic manifests from a small shared YAML emitter

## Context

Generated Kubernetes/OpenShift manifests end up in GitOps repositories. There, noisy diffs (key
reordering, timestamps, quoting changes between library versions) erode trust. The calculator also
has to produce the same bytes as the CLI.

## Decision

Build manifests as plain dictionaries in a fixed key order and serialise them with `yamlgen.py`.
This small emitter supports mappings, sequences, strings, integers and booleans. Strings are
written plain when unambiguous and JSON-quoted otherwise, which is valid YAML. The emitter is
ported to JS and covered by the parity vectors. Tests parse the output with PyYAML, check its
structure, and compare it with committed snapshots.

The security defaults are fixed, not optional: no privilege escalation, all capabilities dropped,
`RuntimeDefault` seccomp, a non-root user, Secret references for tokens, and vLLM usage telemetry
turned off. On OpenShift the restricted SCC assigns the UID; on Kubernetes a fixed non-root UID is
set.

## Consequences

The CLI, the API and the browser produce byte-identical output, and snapshot diffs show only
intended changes. The emitter does not support floats or anchors, by design. Teams that need Helm
or Kustomize can wrap the generated files. Server-side `kubectl apply --dry-run` validation is
still on the roadmap.
