# Architecture boundaries

TicketAutomation uses explicit dependency layers with provider-neutral domain
and application contracts. Concrete provider code is isolated under
`providers`, and `composition` is the only package that assembles providers with
application workflows.

```mermaid
flowchart LR
    Presentation[presentation] --> Application[application]
    Composition[composition] --> Presentation
    Composition --> Application
    Composition --> Providers[providers]
    Composition --> Infrastructure[infrastructure]
    Providers --> Ports[application ports]
    Infrastructure --> Ports
    Providers --> Domain[domain]
    Infrastructure --> Domain
    Application --> Domain
```

## Layer responsibilities

- `domain` owns provider-neutral business concepts, values, and invariants. It
  has no dependency on application orchestration, adapters, presentation, CLI,
  subprocess, filesystem, or Git code.
- `application` owns use cases and the ports they require. It may depend on the
  domain. It does not depend on concrete providers or infrastructure.
- `providers` contains concrete agent adapters. An adapter may depend on domain
  contracts and application ports, but it does not depend on lifecycle stage
  implementations.
- `infrastructure` contains concrete persistence, process, filesystem, and Git
  adapters. Infrastructure implements application-owned ports.
- `presentation` translates user input and renders user-facing output. It calls
  application use cases and is never imported by an inward layer or adapter.
- `composition` selects concrete adapters and connects them to application use
  cases. Provider selection and process startup belong here.

The dependency direction is inward: presentation and composition call the
application, and the application calls the domain. Concrete adapters point to
ports owned by `application`. The protected runtime-policy modules do not import
or construct adapters; composition supplies their concrete collaborators. The
legacy scope described below still contains application modules with direct I/O,
so this is a bounded guarantee rather than a claim that every application module
is I/O-free.

## Application-owned runtime boundaries

The writable-operation, handoff-acceptance, and verification policies use four
small application-owned contracts. Production composition in
`ticket_automation.composition.root` supplies their adapters.

| Responsibility | Application contract | Production adapter and concrete work |
| --- | --- | --- |
| Workspace inspection | `application.ports.inspection.InspectionPolicy` and `InspectionIncomplete`; `application.ports.workspace.WorkspaceInspector` and `WorkspaceInspectorFactory` | `infrastructure.workspace.GitWorkspaceInspector`; physical workspace identity, Git state, bounded snapshot and environment capture, hashes, and changed-file inspection through the concrete `ticket_automation.inspection` runtime |
| Writable evidence | `application.ports.evidence.GuardedEvidenceStore` | `infrastructure.evidence.FileSystemGuardedEvidenceStore`; bound attempt reads, owner-token and current-record revalidation, execution/guard evidence writes, and atomic attempt transitions |
| Handoff evidence | `application.ports.handoff_evidence.HandoffEvidenceStore` | `infrastructure.handoff_evidence.FileSystemHandoffEvidenceStore`; reporting-attempt binding, strict persisted evidence loading, schema validation, and ownership revalidation |
| Verification execution | `application.ports.verification.VerificationProcessRunner` | `infrastructure.verification.SubprocessVerificationRunner`; launch, bounded capture, timeout, containment, termination, and descendant reaping through the existing process supervisor |

`GuardedWritableOperation` and `HandoffAcceptanceService` receive these
collaborators explicitly. Verification policy receives a
`VerificationProcessRunner`; it chooses commands and interprets typed results,
while the adapter owns subprocess mechanics. Lifecycle composition creates a
workspace inspector from the run's resolved inspection policy, so resume uses
the policy frozen into the run rather than current local configuration.
Handoff uses one application-typed inspection session across its initial
snapshot, patch capture, and final snapshot. The concrete session retains the
existing cumulative deadline. `application.ports.inspection.InspectionPolicy`
owns the immutable limits, defaults, and validation used by configuration,
resolved-policy persistence, workspace ports, and concrete adapters.
`application.ports.inspection.InspectionIncomplete` is the inward failure
category used to preserve repository-uncertain timeout handling. The flat
`ticket_automation.inspection` module points inward to those values and owns the
mutable monotonic budget, worker supervision, command execution, diagnostics,
and cleanup evidence. Application ports do not import that concrete runtime.

The port values contain facts and decisions, not open repositories, file
handles, persistence callbacks, or mutable adapter objects. `pathlib.Path` is
permitted as an inert path value. Constructing a path does not inspect the
filesystem; opening, resolving, statting, enumerating, or mutating one belongs
behind an adapter. Pure codecs, fingerprints, comparisons, timestamp creation,
and path-shape validation may remain inward when they do not perform I/O. The
handoff evidence request currently reuses the immutable `RunRecord`,
`StageAttempt`, and `RunOwnership` values from the established persistence
contract; the adapter alone uses them to access storage.

Provider-specific configuration, command construction, failure details, and
native diagnostic evidence live in the corresponding package under `providers`.
Application and domain code use provider-neutral policy and evidence contracts.
A provider-neutral evidence envelope may reference native provider artifacts,
but those artifacts and their codecs remain with the provider.

Run persistence stores a provider-neutral resolved policy. Its core records the
repository, verification, task assignments, access/capability/timeout/network
task requirements, package source, and provider-neutral prompt and
result-contract hashes. Each referenced provider
has a typed ID, adapter policy version, declared capabilities, and an opaque JSON
payload. Only the matching registered adapter encodes, decodes, validates, and
interprets that payload. Resume rejects unknown providers, adapter policy version
changes, capability changes, and invalid payloads before constructing an
executor. Composition retains the provider registry and supplies application
workflows with a provider-neutral factory port that accepts the persisted
policy; application code never receives the registry itself.

Provider-neutral task deadlines are configured by phase and persisted in each
task's execution policy. Concrete adapters own live protocol observation and OS
containment. In particular, Codex JSONL terminal parsing, Node/wrapper process
details, Windows Job Objects, and POSIX process groups never cross into the
domain or lifecycle controller. Adapters propagate unconfirmed invocation
cleanup through the provider-neutral failure vocabulary, so writable lifecycle
policy can treat it as repository uncertainty without interpreting native
containment metadata.

Run and attempt paths are ownership boundaries as well as naming conventions.
Resume accepts only a direct, non-linked run directory whose persisted identity
matches its directory. Attempt creation, loading, and mutation resolve through
the same physically confined layout. The run token is bound during new-run
reservation and is the token returned to lifecycle execution; it is not reacquired
from the path after snapshot persistence. Each active attempt layout also binds the
physical identities of its attempts root and attempt directory across provider and
verification calls. Replacement of either directory stops before post-call evidence
or attempt updates are written. Mutable text artifacts are atomically replaced, and
immutable text/byte artifacts are exclusively created, so pre-existing file links
cannot redirect an authoritative or diagnostic write.
Attempt updates prepare and flush their replacement payload before entering a
short per-attempt commit fence. Inside that fence they revalidate the complete
previously loaded record and perform the atomic replacement. Lifecycle
finalisation therefore does not wait on a recorder blocked while preparing its
write, and a delayed recorder cannot overwrite a newer finalized attempt record.
The bound run token is also required by authoritative lifecycle reads after it is
acquired. Resume, handoff, correction planning, review, verification evidence, and
terminal reporting therefore reject a replaced run directory instead of rebinding
to and interpreting the replacement.

## Enforced rules

The AST fitness checks in `tests/architecture_fitness.py` inspect source without
importing production modules. They enforce the package dependency direction,
keep concrete provider names out of domain and application code, and reject an
import of a leading-underscore symbol from another module. A private symbol is
local to the module that defines it; sharing behavior requires a public contract
owned by the appropriate layer.

Runtime-boundary checks use resolved module identities, including flat modules.
The guarded-operation and handoff modules, new application ports, and new
application modules reject concrete Git/workspace, persistence, process,
inspection, provider, presentation, and composition dependencies. The concrete
inspection classification includes `ticket_automation.inspection`; the pure
`application.ports.inspection.InspectionPolicy` remains a permitted inward
dependency. Verification policy also rejects the concrete subprocess adapter.
Probes cover absolute and relative imports, aliases, function-local imports,
`TYPE_CHECKING` imports, known concrete symbols imported through wrappers, and
supported filesystem calls through local aliases. `Path` values and the pure
`timestamp_now` helper are positive cases.
Literal `__import__` and `importlib.import_module` calls are rejected in the
protected scope; dynamic imports are prohibited as a boundary bypass and are not
claimed to be generally statically resolved.

The review's three examples now fail independently when placed in a protected
application module: `GitRepository`, `atomic_write_json`, and `subprocess` are
all classified by responsibility rather than directory name.

The remaining legacy application runtime modules are listed explicitly in
`LEGACY_APPLICATION_RUNTIME_MODULES` in the fitness rule. They include lifecycle
handler/orchestration modules, `application.agent_execution`, and the older
reporting/final-patch port bridges. Flat orchestration modules such as
`workflow.py`, `attempts.py`, `runs.py`, `review.py`, and `verification.py`
still coordinate some persistence or filesystem helpers under their existing
rules. This ticket does not present those adjacent modules as fully extracted.
The named guarded-operation and handoff policies are not exempt, and
verification cannot import a concrete process implementation. Adding an
unclassified application module automatically places it in the protected
runtime scope; moving an adapter to a new flat module or importing a known
concrete symbol through a wrapper does not create an allowed route.
