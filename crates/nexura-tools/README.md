# nexura-tools

Agent toolkits for Nexura, ported from the Python `nexura-agents` package (`openapi/`,
`filesystem.py`, `web_tools.py`, `network/`, `skills.py`, `harness.py`, `prompts.py`,
`tokenizers.py`, `diagrams.py`). Everything is a plain `nexura_core::Tool`, so it works with
`nexura-agents`, graphs and workflows alike. All HTTP goes through
`nexura_core::http::HttpTransport` (tests use `MockTransport`; no live network, no API keys).

## Example

```rust
use std::sync::Arc;
use nexura_agents::Agent;
use nexura_tools::*;

// OpenAPI -> tools (writes need approval by default, credentials never reach the model)
let api = OpenApiToolset::from_json_str(
    &std::fs::read_to_string("petstore.json")?,
    OpenApiOptions {
        auth: Some(ApiAuth::Bearer(std::env::var("PETSTORE_TOKEN")?)),
        prefix: Some("pets".into()),
        ..Default::default()
    },
)?;

// jailed workspace + skills + todo list
let harness = Harness {
    filesystem: Some(ScopedFilesystem::open("/srv/agent-workspace", FsLimits::default())?),
    skills: Some(SkillLibrary::from_directory("/srv/skills")?),
    todo: true,
    require_write_approval: true,
};

let web = WebFetchTool::new(WebFetchConfig::default())?; // SSRF-safe, pinned transport

let agent = Agent::builder("Ops")
    .model(model)
    .toolkit(api.tools())
    .toolkit([Arc::new(web) as Arc<dyn nexura_core::Tool>])
    .harness(&harness, "You operate the pet store.", &[])   // adds the skills catalog to the prompt
    .build()?;

println!("{}", agent_mermaid(&agent, true));
```

## Features

| Module | What it does |
|---|---|
| `openapi` | OpenAPI 3.x (JSON) to one tool per operation: `operationId` names (sanitised, optional prefix, uniqueness enforced), JSON-schema input from path / query / header params plus a `body` property, internal `$ref`s resolved (external refs rejected, cycles stop expanding, node budget against reference bombs), server variables, path-level parameter inheritance, reserved header params ignored. Auth: operator headers, `ApiAuth::{Bearer, Basic, ApiKey(header/query/cookie)}`, or per-scheme `Credential`s chosen from the spec's `security` (first satisfiable alternative; `security: []` means none). Writes (every method except GET/HEAD) and `x-gated` operations require approval under the default `ApprovalPolicy::Writes`. `read_only` / `idempotent` operation lists set the durable-recovery effect (default non-idempotent). Idempotency key forwarded as `Idempotency-Key`. Results are `{"status_code","body"}`, truncated to `max_result_chars`, response size capped. Credentials are scrubbed from error text. |
| `filesystem` | `ScopedFilesystem` (memory or directory) with `fs_read`, `fs_list`, `fs_search` (pure) and `fs_write`, `fs_edit` (non-idempotent, approval-gated on request). Relative paths only, no `..`/absolute/`\`/`:`/control chars, 16 components, 1024 chars. On disk: `lstat` walk refusing symlinks, `O_NOFOLLOW` opens, regular + single-link files only, atomic temp-file writes (0600), size/total/entry caps. |
| `netpolicy` | `DestinationPolicy` (`allow_loopback`, `allow_private_ranges`, `allowed_hosts`, `allowed_schemes`), `classify_address` (metadata ranges never allowed, IPv4-in-IPv6 unwrapped), `Resolver` seam (`SystemResolver`, `StaticResolver`), `PinnedTransport` (resolve once, check every address, connect only to those, no redirects/proxies), `redact_headers`. |
| `web` | `WebFetchTool` (GET only, per-hop policy + domain allow-list, redirects off or validated, byte and time limits, content-type allow-list, charset decoding, HTML to text) and `WebSearchTool` over the `SearchProvider` trait (`StaticSearchProvider` for offline use). |
| `skills` | `Skill` / `SkillLibrary`: front-matter parsing for the `nexura` layout and the stricter `agent-skills` YAML subset, directory discovery with link/size/entry caps, text-only resources (scripts refused), versions + labels, export/import (`nexura-skills/1`), Python-compatible `sha256`, `catalog()`, `load_skill` and `read_skill_resource` tools (progressive disclosure). |
| `harness` | `Harness { skills, filesystem, todo, require_write_approval }` builds `AgentTool`s; `write_todos` / `read_todos` keep the plan in run state. |
| `prompts` | `PromptRegistry` over `InMemoryPromptStore` / `FilePromptStore`: name/version/labels/metadata/created_at/sha256 per version, `{{ var }}` / dotted lookup templates, escapes, single-pass rendering, label promotion, `PromptInstructions` records `{name, version, sha256}` in run metadata (`nexura.prompt`). |
| `tokenizers` | `HeuristicTokenEstimator`, `CharacterTokenEstimator`, `WordTokenEstimator` behind `TokenEstimator`. |
| `diagrams` | `agent_mermaid` / `team_mermaid`: `flowchart LR` with `classDef agent` / `classDef tool`, `(approval)` marks, dotted `handoff` edges, `as tool:` edges. |
| `integration` | `AgentBuilderExt` (`toolkit`, `harness`, `prompt`), `to_agent_tool` (keeps the `origin:` tag as tool origin). |

## Verified vs not

Verified by `cargo test -p nexura-tools` (offline): exact outgoing HTTP requests (URL, query
encoding, headers, JSON body, idempotency key) for a petstore-like fixture spec; auth schemes;
approval flags and effects; policy denial before any request is sent; SSRF address table (metadata,
loopback, private, mapped / NAT64 / 6to4 / Teredo, decimal and hex IPv4 spellings), allow-lists,
redirect validation per hop; filesystem jail escapes with `..`, absolute paths, symlinked
directories and files, hard links and FIFOs on a real temp directory; skills discovery and front
matter edge cases; prompt versioning, digest verification, tampering, concurrent registration;
Mermaid output.

Not verified: behaviour against real servers, DNS or TLS (the `PinnedTransport` network path is
only tested up to the point where it refuses a destination); Windows.

## Known gaps (also listed in the report of the crate's author)

* OpenAPI specs must be JSON; YAML is not parsed (convert first). Only `application/json` request
  bodies; cookie parameters are not exposed; `$ref` only inside the same document.
* No Landlock layer for the filesystem: operations are path based, so a local attacker who can
  rename directories inside the root *during* an operation can win a race. Use a root only the
  agent writes to. Directory workspaces and directory skills are Unix only.
* No vendor `SearchProvider` implementations (the trait and an offline provider are provided).
* `diagrams`: an agent exposed with `as_tool` is drawn as a leaf node (its tools are not
  expanded); there is no `enabled` / `conditional` marking.
* `write_todos` has no replay receipts (a replayed call after a crash bumps the revision again).
* `redact_secret_text` (free-text secret scrubbing) of the Python network package is not ported;
  tools scrub only the credentials they were configured with.

## Design notes

* The network policy is implemented here (`netpolicy`) instead of reusing
  `nexura-connectors::security`: the web and OpenAPI tools need `http` as well as `https`, a
  loopback / private distinction with per-host allow-lists, and no dependency on the connectors
  crate (which pulls in the Bedrock provider).
* `ApprovalPolicy::Writes` is the default for OpenAPI tools (the Python function defaults to no
  approval, but its operation module refuses writes without one).
* `PromptInstructions::into_fn` cannot fail (`instructions_fn` is infallible), so resolution
  errors surface in-band as `[nexura prompt error: ...]`; call `build()` first (fails eagerly) or
  `render()` for a fallible path.
* `OPTIONS` operations are parsed but get no tool (the core transport has no such method).
* Extra dependency not in the workspace table: `libc = "0.2"` (`O_NOFOLLOW`, `flock`).

## What would help in other crates

* `nexura-agents`: a fallible instructions provider; `AgentTool` exposing the wrapped agent and
  its `enabled` rule (richer diagrams); an approval scope on tools (Python `approval_scope`, used
  for filesystem / todo tools).
