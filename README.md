# NEAR AI Cloud API

A Rust-based cloud API for AI model inference and organization administration. Part of the NEAR AI platform alongside the Chat API.

## Quick Start

### Prerequisites

- **Rust** (latest stable version)
- **Docker & Docker Compose** (for local development)

### Development Setup

1. **Clone the repository**:
   ```bash
   git clone <repository-url>
   cd cloud-api
   ```

2. **Start services with Docker Compose**:
   ```bash
   docker-compose up -d
   ```

   This starts:
   - PostgreSQL database on port 5432
   - NEAR AI Cloud API on port 3000

3. **Run without Docker**:
   ```bash
   make dev
   ```

   This starts the API server on http://localhost:3000.

For an end-to-end walkthrough — seeding an API key and
exercising chat completions with `curl` — see
[`docs/local-development.md`](docs/local-development.md).

## Testing

### Prerequisites for Testing

- [`cargo-nextest`](https://nexte.st/docs/installation/pre-built-binaries/) 0.9.98 or newer (`cargo install cargo-nextest --locked`)

### Run Tests

```bash
# Run unit tests only
make test-unit

# Run integration/e2e tests only
make test-integration

# Run both unit and integration tests
make test
```

### vLLM Integration Tests

The vLLM integration tests require a running vLLM instance. Configure using environment variables:

```bash
# Configure vLLM endpoint
export VLLM_BASE_URL=http://localhost:8002
export VLLM_API_KEY=your_vllm_api_key_here  # Optional
export VLLM_TEST_TIMEOUT_SECS=30  # Optional

# Run vLLM integration tests
cargo nextest run --test integration_tests
```

If not set, tests will use default values but may fail if vLLM is not running at the default URL.

## Configuration

The application uses YAML configuration files located in the `config/` directory.

## Security

This project uses [cargo-audit](https://github.com/RustSec/cargo-audit) to check for security vulnerabilities in dependencies. The audit runs automatically:

- On every push/PR that modifies `Cargo.toml` or `Cargo.lock`
- Daily at midnight UTC to catch newly published advisories

Failed audits will block PRs. To run locally:

```bash
cargo install cargo-audit
cargo audit
```

Known advisories without available fixes are documented and ignored in `.cargo/audit.toml`.

### Dependabot

[Dependabot](https://docs.github.com/en/code-security/dependabot) is enabled to automatically create PRs for:

- **Cargo dependencies**: Weekly updates for Rust crates
- **GitHub Actions**: Weekly updates for workflow actions

## Contributing

Before committing code:

Run all checks with a single command:

```bash
make preflight
```

This runs:
- Clippy linter (strict mode with `-D warnings`)
- Code formatting check and fix
- Unit tests
- Full build

Once all checks pass, you're ready to commit!


## API Documentation

For Jev and self-hosted decision models, see [System One integration](docs/jev-systemone.md).

### Removed endpoints

Account, organization, workspace, API key, usage, credit transfer, billing, sign-in and
access-token endpoints are served by cloud-platform at the same paths. This service answers
them with `410 Gone` and a static body, without authentication. The
`/v1/files` endpoints are not registered and answer `404`.

### Stateless Responses

`POST /v1/responses` remains stateless and does not accept a conversation
reference, response history, or File input. Both transports normalize omitted
or null `store` to `false` and reject `store: true`. Clients must send any
inference history needed for a request themselves. After alias resolution,
canonical `openai/` models use one native provider Responses inference; other
models use the typed adapter, with a bounded inference loop for hosted web
search. Both paths keep no response/item history. Clients execute
`function` and `custom` tools, including tools grouped in a `namespace`, then
replay the calls and results in their next request. See the [Responses compatibility and
replay guide](docs/local-development.md#stateless-responses-and-attestation-retention)
for streaming, reasoning, Codex tool declarations, and grammar support.

Interactive API documentation is available when running the server:

- **Scalar UI**: `http://localhost:3000/docs` - Modern, beautiful API documentation with interactive playground
- **OpenAPI Spec**: `http://localhost:3000/api-docs/openapi.json` - Machine-readable OpenAPI specification

The documentation is generated from Rust code using [utoipa](https://github.com/juhaku/utoipa) and served via Scalar for an enhanced developer experience.

## License 

Licensed under the [PolyForm Strict License 1.0.0](LICENSE).
